package broker

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// Leases put every GPU user that is not ollama, the turbo llama-server or
// cvoiced behind the broker. A job asks for room before it loads a model
// (POST /gpu-share/lease); the broker makes room by reclaiming lower classes,
// or holds the request until it can. Anything on CUDA without a lease is still
// seen: it shows up as an "unleased" tenant and is reclaimed by parking.
//
// A lease is normally bound to a pid and lives exactly as long as that
// process, so a client cannot forget to release it. VRAM is attributed through
// the process tree: a worker subprocess spawned by the leased pid counts
// against its lease.

type LeaseReq struct {
	Name     string `json:"name"`
	MiB      int    `json:"mib"`
	Class    string `json:"class"`
	PID      int    `json:"pid,omitempty"`
	Reclaim  string `json:"reclaim,omitempty"` // park (default), stop, yield, restart, none
	YieldURL string `json:"yield_url,omitempty"`
	StopCmd  string `json:"stop_cmd,omitempty"`
	Unit     string `json:"unit,omitempty"`
	WaitS    int    `json:"wait_s,omitempty"`
	// Reloadable: a server that is cheap to bring back (stop/yield/restart).
	// While not marked busy (lease/busy) it yields to any admitted load, like
	// an idle ollama model; while busy, only to a strictly higher class.
	Reloadable bool `json:"reloadable,omitempty"`
}

type jobLease struct {
	LeaseReq
	ID      string    `json:"id"`
	Prio    int       `json:"prio"`
	NeedMiB int       `json:"need_mib"` // what was reserved: max(asked, learned)
	PeakMiB int       `json:"peak_mib"` // measured, whole process tree
	Granted time.Time `json:"granted"`
	Expires time.Time `json:"expires,omitempty"` // only without a pid
	// Busy counts lease/busy marks; a client that died mid-request would
	// leave it up, so it lapses busyTTL after the last mark.
	Busy     int       `json:"busy,omitempty"`
	BusyMark time.Time `json:"busy_mark,omitempty"`
}

const busyTTL = 15 * time.Minute

type LeaseGrant struct {
	ID      string `json:"lease"`
	NeedMiB int    `json:"need_mib"`
	TTLS    int    `json:"ttl_s,omitempty"`
	Plan    *Plan  `json:"plan,omitempty"`
	// Unmanaged: the broker could not read the GPU and let the job through.
	Unmanaged bool `json:"unmanaged,omitempty"`
}

// HeldError is a lease that could not get room within its wait.
type HeldError struct{ Reason string }

func (e *HeldError) Error() string { return "held: " + e.Reason }

var reclaims = map[string]bool{"park": true, "stop": true, "yield": true, "restart": true, "none": true}

func (b *Broker) classPrio(c string) (int, bool) {
	p, ok := Classes[c]
	return p, ok && c != "call" // calls use call/begin
}

func (b *Broker) unleasedPrio() int {
	return Classes[b.Cfg.Lease.UnleasedYieldsTo] - 1
}

func newID() string {
	var r [6]byte
	rand.Read(r[:])
	return hex.EncodeToString(r[:])
}

func validate(r *LeaseReq) error {
	if r.Name == "" {
		return errors.New("name is required")
	}
	if r.MiB <= 0 {
		return errors.New("mib (a VRAM estimate) is required; the broker learns the real figure per name")
	}
	if r.Reclaim == "" {
		r.Reclaim = "park"
	}
	if !reclaims[r.Reclaim] {
		return fmt.Errorf("reclaim %q: want park, stop, yield, restart or none", r.Reclaim)
	}
	switch {
	case r.Reclaim == "yield" && r.YieldURL == "":
		return errors.New("reclaim yield needs yield_url")
	case r.Reclaim == "restart" && r.Unit == "":
		return errors.New("reclaim restart needs unit")
	case (r.Reclaim == "park" || r.Reclaim == "stop") && r.PID <= 0 && r.StopCmd == "":
		return errors.New("reclaim " + r.Reclaim + " needs pid (or stop_cmd for stop)")
	case r.Reloadable && (r.Reclaim == "park" || r.Reclaim == "none"):
		return errors.New("reloadable needs reclaim stop, yield or restart")
	}
	return nil
}

// Lease admits a job: it returns once there is room (making it by reclaiming
// lower classes), or a *HeldError after wait_s.
func (b *Broker) Lease(ctx context.Context, r LeaseReq) (LeaseGrant, error) {
	if r.Class == "" {
		r.Class = "batch"
	}
	prio, ok := b.classPrio(r.Class)
	if !ok {
		return LeaseGrant{}, fmt.Errorf("class %q: want interactive, llm or batch (calls use call/begin)", r.Class)
	}
	if err := validate(&r); err != nil {
		return LeaseGrant{}, err
	}
	wait := r.WaitS
	if wait <= 0 {
		wait = b.Cfg.Lease.DefaultWaitS
	}
	if wait > b.Cfg.Lease.MaxWaitS {
		wait = b.Cfg.Lease.MaxWaitS
	}
	id := newID()
	b.mu.Lock()
	b.waiting[id] = prio
	b.mu.Unlock()
	defer func() {
		b.mu.Lock()
		delete(b.waiting, id)
		b.wakeCallWaitersLocked() // a lower class may be waiting behind this one
		b.mu.Unlock()
	}()

	// Wall clock, not env.now: this is a real wait on a real HTTP request.
	deadline := time.Now().Add(time.Duration(wait) * time.Second)
	lastWhy := ""
	for {
		b.loadMu.Lock()
		g, ts, err := b.Snapshot(ctx)
		if err != nil {
			b.loadMu.Unlock()
			log.Printf("lease %s: snapshot failed (%v); granting unmanaged", r.Name, err)
			l := b.grant(id, prio, r, r.MiB)
			return LeaseGrant{ID: l.ID, NeedMiB: l.NeedMiB, Unmanaged: true, TTLS: b.ttl(l)}, nil
		}
		need := b.leaseNeed(r)
		if lim := g.TotalMiB - b.Cfg.MarginMiB; lim > 0 && need > lim {
			need = lim // a learned peak + 10% can exceed the card; it ran, so it fits
		}
		p, why := b.leasePlan(g, ts, id, prio, r, need)
		if why == "" {
			b.evictFor(ctx, p.Actions, fmt.Sprintf("lease %s (%s)", r.Name, r.Class))
			if !b.waitFree(ctx, need) {
				// A reclaim failed or was refused (parkFailed now hides that
				// victim for a minute): never grant into a full card.
				b.loadMu.Unlock()
				why = "reclaiming did not free the room"
				if why != lastWhy {
					log.Printf("lease %s (%s, %d MiB): holding: %s", r.Name, r.Class, need, why)
					lastWhy = why
				}
				if time.Until(deadline) <= 0 {
					return LeaseGrant{}, &HeldError{Reason: why}
				}
				continue
			}
			l := b.grant(id, prio, r, need)
			b.loadMu.Unlock()
			log.Printf("lease: grant %s %s (%s, %d MiB, pid %d) after %d reclaim(s)", l.ID, r.Name, r.Class, need, r.PID, len(p.Actions))
			return LeaseGrant{ID: l.ID, NeedMiB: need, Plan: &p, TTLS: b.ttl(l)}, nil
		}
		b.mu.Lock()
		wake := b.callWake
		b.mu.Unlock()
		b.loadMu.Unlock()
		if why != lastWhy {
			log.Printf("lease %s (%s, %d MiB): holding: %s", r.Name, r.Class, need, why)
			lastWhy = why
		}
		left := time.Until(deadline)
		if left <= 0 {
			return LeaseGrant{}, &HeldError{Reason: why}
		}
		select {
		case <-wake:
		case <-time.After(min(left, 2*time.Second)):
		case <-ctx.Done():
			return LeaseGrant{}, ctx.Err()
		}
	}
}

func (b *Broker) ttl(l *jobLease) int {
	if l.PID > 0 {
		return 0
	}
	return b.Cfg.Lease.TTLS
}

// leaseNeed: once a name's peak has been measured, it wins over the caller's
// guess (plus 10%), in both directions. A guess is a guess; an overestimate
// must not hold memory forever, nor an underestimate overflow the card.
func (b *Broker) leaseNeed(r LeaseReq) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	if n := b.learnedJob[r.Name]; n > 0 {
		return n + n/10
	}
	return r.MiB
}

// leasePlan decides whether lease id may go ahead now. It returns the
// evictions to run, or a reason to keep holding.
func (b *Broker) leasePlan(g GPU, ts []Tenant, id string, prio int, r LeaseReq, need int) (Plan, string) {
	if b.CallActive() && !b.neverParked(r.PID) {
		return Plan{}, "a live call is up; anything that loads now would be frozen within 5 s"
	}
	b.mu.Lock()
	for oid, op := range b.waiting {
		if oid != id && op > prio {
			b.mu.Unlock()
			return Plan{}, "a higher-class lease is waiting"
		}
	}
	b.mu.Unlock()
	for _, e := range b.ParkedStatus() {
		if e.For != "call" && e.For != "" && e.Prio >= prio {
			return Plan{}, fmt.Sprintf("pid %d (%s) was parked first and resumes before this", e.PID, short(e.Cmd))
		}
	}
	p := MakePlan(PlanIn{TotalMiB: g.TotalMiB, UsedMiB: g.UsedMiB, MarginMiB: b.Cfg.MarginMiB, Tenants: ts,
		CallActive: b.CallActive(), ReserveMiB: b.Cfg.Call.ReserveMiB, NeedMiB: need, ReqPrio: prio,
		PendingMiB: b.pendingMiB(ts), TargetKey: "lease:" + r.Name})
	if p.Hold || p.Short {
		return p, p.Reason
	}
	return p, ""
}

func (b *Broker) neverParked(pid int) bool {
	if pid <= 0 {
		return false
	}
	pi, ok := b.env.proc(pid)
	if !ok {
		return false
	}
	for _, u := range b.Cfg.Park.NeverUnits {
		if pi.Unit == u {
			return true
		}
	}
	return false
}

func (b *Broker) grant(id string, prio int, r LeaseReq, need int) *jobLease {
	l := &jobLease{LeaseReq: r, ID: id, Prio: prio, NeedMiB: need, Granted: b.env.now()}
	if r.PID <= 0 {
		l.Expires = b.env.now().Add(time.Duration(b.Cfg.Lease.TTLS) * time.Second)
	}
	b.mu.Lock()
	b.jobs[id] = l
	b.lastAdmit = l.Granted
	b.mu.Unlock()
	return l
}

func (b *Broker) LeaseRenew(id string) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	l, ok := b.jobs[id]
	if !ok {
		return false
	}
	if l.PID <= 0 {
		l.Expires = b.env.now().Add(time.Duration(b.Cfg.Lease.TTLS) * time.Second)
	}
	return true
}

// LeaseBusy marks a reloadable lease's server busy (a request in progress) or
// done with one.
func (b *Broker) LeaseBusy(id string, busy bool) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	l, ok := b.jobs[id]
	if !ok {
		return false
	}
	if busy {
		l.Busy++
	} else if l.Busy > 0 {
		l.Busy--
	}
	l.BusyMark = b.env.now()
	return true
}

func (l *jobLease) busyNow(now time.Time) int {
	if l.Busy > 0 && now.Sub(l.BusyMark) > busyTTL {
		return 0
	}
	return l.Busy
}

func (b *Broker) LeaseRelease(id, why string) bool {
	b.mu.Lock()
	l, ok := b.jobs[id]
	if ok {
		delete(b.jobs, id)
		b.wakeCallWaitersLocked()
	}
	b.mu.Unlock()
	if ok {
		log.Printf("lease: release %s %s (peak %d MiB): %s", id, l.Name, l.PeakMiB, why)
		b.saveLearned()
	}
	return ok
}

// pendingMiB is VRAM granted to leases whose process has not loaded it yet.
// Without it, two leases granted back to back would both count the same free
// memory.
func (b *Broker) pendingMiB(ts []Tenant) int {
	have := map[string]int{}
	for _, t := range ts {
		if t.Kind == "lease" {
			have[t.Lease] = t.MiB
		}
	}
	grace := time.Duration(b.Cfg.Lease.LoadGraceS) * time.Second
	b.mu.Lock()
	defer b.mu.Unlock()
	n := 0
	for id, l := range b.jobs {
		if b.env.now().Sub(l.Granted) > grace || l.PeakMiB >= l.NeedMiB {
			continue
		}
		if d := l.NeedMiB - have[id]; d > 0 {
			n += d
		}
	}
	return n
}

// attribute splits the CUDA processes that no built-in tenant owns into lease
// tenants (by process tree) and unleased ones. Caller holds b.mu.
func (b *Broker) attributeLocked(procs map[int]int, known map[int]bool) []Tenant {
	byPID := map[int]*jobLease{}
	for _, l := range b.jobs {
		if l.PID > 0 {
			byPID[l.PID] = l
		}
	}
	lt := map[string]*Tenant{}
	var out []Tenant
	pids := make([]int, 0, len(procs))
	for pid := range procs {
		pids = append(pids, pid)
	}
	sort.Ints(pids)
	for _, pid := range pids {
		mib := procs[pid]
		if known[pid] || mib <= 0 {
			continue
		}
		if l := b.leaseOf(pid, byPID); l != nil {
			t := lt[l.ID]
			if t == nil {
				t = &Tenant{Kind: "lease", Name: l.Name, Prio: l.Prio, Class: l.Class, Reclaim: l.Reclaim, Lease: l.ID,
					Reloadable: l.Reloadable, Inflight: l.busyNow(b.env.now()), pidMiB: map[int]int{}}
				lt[l.ID] = t
			}
			t.MiB += mib
			t.PIDs = append(t.PIDs, pid)
			t.pidMiB[pid] = mib
			if t.Reclaim == "park" && b.parkRefused(pid) {
				t.Reclaim = "none"
			}
			continue
		}
		if b.notParkable(pid, mib) != "" {
			continue
		}
		pi, _ := b.env.proc(pid)
		rc := "park"
		if b.parkRefused(pid) {
			rc = "none" // parking it just failed or was unsafe; do not plan on it for a minute
		}
		out = append(out, Tenant{Kind: "unleased", Name: short(pi.Cmd), MiB: mib, Prio: b.unleasedPrio(),
			Class: "unleased", Reclaim: rc, PIDs: []int{pid}, pidMiB: map[int]int{pid: mib}})
	}
	for id, t := range lt {
		l := b.jobs[id]
		if t.MiB > l.PeakMiB {
			l.PeakMiB = t.MiB
			if t.MiB > b.learnedJob[l.Name] {
				b.learnedJob[l.Name] = t.MiB
			}
		}
		out = append(out, *t)
	}
	// Leases granted but not loaded yet still appear, so status shows them.
	for id, l := range b.jobs {
		if lt[id] == nil {
			out = append(out, Tenant{Kind: "lease", Name: l.Name, Prio: l.Prio, Class: l.Class, Reclaim: l.Reclaim, Lease: id})
		}
	}
	return out
}

// leaseOf walks pid's ancestors (at most 32) looking for a leased pid.
func (b *Broker) leaseOf(pid int, byPID map[int]*jobLease) *jobLease {
	for i := 0; i < 32 && pid > 1; i++ {
		if l := byPID[pid]; l != nil {
			return l
		}
		pid = b.env.ppid(pid)
	}
	return nil
}

// reapLeases drops leases whose process is gone or whose TTL ran out.
func (b *Broker) reapLeases() {
	now := b.env.now()
	type gone struct{ id, why string }
	var gs []gone
	b.mu.Lock()
	for id, l := range b.jobs {
		switch {
		case l.PID > 0 && !b.env.alive(l.PID):
			gs = append(gs, gone{id, fmt.Sprintf("pid %d exited", l.PID)})
		case l.PID <= 0 && now.After(l.Expires):
			gs = append(gs, gone{id, "ttl expired without renew"})
		}
	}
	b.mu.Unlock()
	for _, g := range gs {
		b.LeaseRelease(g.id, g.why)
	}
}

// reclaimJob takes a lease or unleased tenant's VRAM back.
func (b *Broker) reclaimJob(ctx context.Context, t Tenant, forWhom string) (string, error) {
	switch t.Reclaim {
	case "park":
		if b.Seethis == nil {
			return "park", errors.New("parking is off (seethis missing or park.enabled false)")
		}
		pids := append([]int(nil), t.PIDs...)
		sort.Slice(pids, func(i, j int) bool { return t.pidMiB[pids[i]] > t.pidMiB[pids[j]] })
		b.parkOp.Lock()
		defer b.parkOp.Unlock()
		for _, pid := range pids {
			if !b.isParked(pid) {
				b.parkOne(ctx, pid, t.Kind, t.pidMiB[pid], forWhom, t.Prio)
			}
		}
		return "park", nil
	}
	b.mu.Lock()
	l := b.jobs[t.Lease]
	b.mu.Unlock()
	if l == nil {
		return t.Reclaim, errors.New("lease vanished")
	}
	var err error
	switch t.Reclaim {
	case "stop":
		if l.StopCmd != "" {
			c, cancel := context.WithTimeout(ctx, 30*time.Second)
			err = exec.CommandContext(c, "sh", "-c", l.StopCmd).Run()
			cancel()
		} else {
			err = syscall.Kill(l.PID, syscall.SIGTERM)
		}
	case "yield":
		c, cancel := context.WithTimeout(ctx, 10*time.Second)
		req, _ := http.NewRequestWithContext(c, "POST", l.YieldURL, bytes.NewReader(nil))
		var resp *http.Response
		if resp, err = http.DefaultClient.Do(req); err == nil {
			resp.Body.Close()
			if resp.StatusCode/100 != 2 {
				err = fmt.Errorf("yield: HTTP %d", resp.StatusCode)
			}
		}
		cancel()
	case "restart":
		err = exec.CommandContext(ctx, "systemctl", "--user", "restart", l.Unit).Run()
	}
	if err == nil {
		// The process gave its memory back; it leases again on its next load.
		b.LeaseRelease(l.ID, "reclaimed by "+t.Reclaim+" for "+forWhom)
	}
	return t.Reclaim, err
}

// --- learned VRAM per lease name, kept across restarts ---

func (b *Broker) learnedFile() string { return filepath.Join(b.Cfg.StateDir, "learned-leases.json") }

func (b *Broker) loadLearned() {
	data, err := os.ReadFile(b.learnedFile())
	if err != nil {
		return
	}
	m := map[string]int{}
	if json.Unmarshal(data, &m) == nil {
		b.mu.Lock()
		for k, v := range m {
			b.learnedJob[k] = v
		}
		b.mu.Unlock()
	}
}

func (b *Broker) saveLearned() {
	b.mu.Lock()
	data, _ := json.MarshalIndent(b.learnedJob, "", " ")
	b.mu.Unlock()
	if os.MkdirAll(b.Cfg.StateDir, 0o755) != nil {
		return
	}
	tmp := b.learnedFile() + ".tmp"
	if os.WriteFile(tmp, data, 0o644) == nil {
		os.Rename(tmp, b.learnedFile())
	}
}

// --- reading the machine ---

func readPPID(pid int) int {
	st, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return 0
	}
	// comm may contain spaces and parens; fields resume after the last ')'.
	s := string(st)
	i := strings.LastIndexByte(s, ')')
	if i < 0 {
		return 0
	}
	f := strings.Fields(s[i+1:])
	if len(f) < 2 {
		return 0
	}
	n, _ := strconv.Atoi(f[1])
	return n
}

func pidAlive(pid int) bool {
	st, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return false
	}
	s := string(st)
	i := strings.LastIndexByte(s, ')')
	return i >= 0 && !strings.HasPrefix(strings.TrimSpace(s[i+1:]), "Z")
}

func (b *Broker) parkRefused(pid int) bool {
	b.pmu.Lock()
	defer b.pmu.Unlock()
	t, ok := b.parkFailed[pid]
	return ok && b.env.now().Sub(t) < time.Minute
}

// observeLeases samples lease VRAM on every reconcile tick, so a short job's
// peak is learned even when nothing asked for status while it ran.
func (b *Broker) observeLeases(ctx context.Context) {
	b.mu.Lock()
	n := len(b.jobs)
	b.mu.Unlock()
	if n > 0 {
		b.Snapshot(ctx)
	}
}
