package broker

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Parking: during a call, every other GPU user is frozen with seethis and
// thawed when the call ends.
//
// "Other" means a CUDA process that is not part of the call (cvoiced,
// hotline-calld's Whisper), not ollama (seethis cannot park its runner; ollama
// models keep the unload path in evict), and owned by this uid. The broker's
// own llama-server child is parked too when it is mid-request; an idle one is
// simply stopped by the call plan, which is cheaper than parking it.
//
// Ownership is persisted in state_dir/parked.json, written *before* seethis is
// asked to freeze anything, so a broker that dies between park and resume
// finds its frozen processes again on the next start (LoadParked).

type parkEntry struct {
	ID   string    `json:"id"` // "" while seethis is still working: an intent
	PID  int       `json:"pid"`
	Kind string    `json:"kind"` // "foreign" or "turbo"
	Mode string    `json:"mode"` // "ram" or "disk"
	MiB  int       `json:"mib"`
	Cmd  string    `json:"cmd"`
	At   time.Time `json:"at"`
	// For: who it was parked for. "call" (or "" from before leases) is thawed
	// when the call ends; anything else when its VRAM fits again.
	For  string `json:"for,omitempty"`
	Prio int    `json:"prio,omitempty"`
	// Warn: parked with less RAM to spare than ram_margin_mib (a call may);
	// kept in status so a later OOM kill has an explanation on record.
	Warn  string `json:"warn,omitempty"`
	fails int
}

type procInfo struct {
	UID  int
	Unit string // systemd unit from the cgroup path ("" if none)
	Cmd  string
}

// parkEnv is what parking reads from the machine. Fields are swapped in tests.
type parkEnv struct {
	gpuProcs func(ctx context.Context) (map[int]int, error)
	proc     func(pid int) (procInfo, bool)
	headroom func() int // MiB: MemAvailable + SwapFree
	mainPID  func(unit string) int
	now      func() time.Time
	gpu      func(ctx context.Context) (GPU, error)
	ppid     func(pid int) int
	alive    func(pid int) bool
}

func defaultParkEnv() parkEnv {
	return parkEnv{
		gpuProcs: func(ctx context.Context) (map[int]int, error) {
			g, err := QueryGPU(ctx)
			return g.Procs, err
		},
		proc:     readProc,
		headroom: memHeadroomMiB,
		mainPID:  userUnitMainPID,
		now:      time.Now,
		gpu:      QueryGPU,
		ppid:     readPPID,
		alive:    pidAlive,
	}
}

func (b *Broker) parkFile() string { return filepath.Join(b.Cfg.StateDir, "parked.json") }

// saveParkedLocked writes the ownership file atomically. Caller holds b.pmu.
func (b *Broker) saveParkedLocked() {
	if err := os.MkdirAll(b.Cfg.StateDir, 0o755); err != nil {
		log.Printf("park: state dir: %v", err)
		return
	}
	data, _ := json.MarshalIndent(b.parked, "", " ")
	tmp := b.parkFile() + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		log.Printf("park: write %s: %v", tmp, err)
		return
	}
	if err := os.Rename(tmp, b.parkFile()); err != nil {
		log.Printf("park: rename: %v", err)
	}
}

// LoadParked re-adopts what an earlier broker froze. Run once at startup,
// before the reconcile loop: entries seethis still holds are kept (and thawed
// by the next SyncParking if no call is up); an intent whose PID seethis now
// holds is adopted; everything else was resumed or lost elsewhere and is dropped.
func (b *Broker) LoadParked(ctx context.Context) {
	if b.Seethis == nil {
		return
	}
	data, err := os.ReadFile(b.parkFile())
	if err != nil {
		return
	}
	var es []parkEntry
	if err := json.Unmarshal(data, &es); err != nil {
		log.Printf("park: %s unreadable (%v); ignoring it", b.parkFile(), err)
		return
	}
	live, err := b.Seethis.Live(ctx)
	if err != nil {
		// Keep the file as is: without seethis we cannot tell, and dropping
		// the entries would orphan whatever is frozen.
		log.Printf("park: seethis status failed at startup (%v); keeping %d owned entries", err, len(es))
		b.pmu.Lock()
		b.parked = es
		b.pmu.Unlock()
		return
	}
	var keep []parkEntry
	for _, e := range es {
		r, ok := findLive(live, e)
		if !ok {
			log.Printf("park: owned %s pid %d is no longer frozen (resumed elsewhere or lost); dropping", e.ID, e.PID)
			continue
		}
		if e.ID == "" {
			log.Printf("park: adopting %s pid %d (frozen just before the last broker exited)", r.ID, r.PID)
		}
		e.ID = r.ID
		keep = append(keep, e)
	}
	b.pmu.Lock()
	b.parked = keep
	b.saveParkedLocked()
	b.pmu.Unlock()
	if len(keep) > 0 {
		log.Printf("park: %d frozen process(es) re-adopted from the last run", len(keep))
	}
}

func findLive(live []ParkRec, e parkEntry) (ParkRec, bool) {
	for _, r := range live {
		if (e.ID != "" && r.ID == e.ID) || (e.ID == "" && r.PID == e.PID) {
			return r, true
		}
	}
	return ParkRec{}, false
}

func (b *Broker) isParked(pid int) bool {
	if pid <= 0 {
		return false
	}
	b.pmu.Lock()
	defer b.pmu.Unlock()
	return b.isParkedPMU(pid)
}

// isParkedLocked is isParked for a caller holding b.mu (b.pmu nests inside it).
func (b *Broker) isParkedLocked(pid int) bool {
	b.pmu.Lock()
	defer b.pmu.Unlock()
	return b.isParkedPMU(pid)
}

func (b *Broker) isParkedPMU(pid int) bool {
	for _, e := range b.parked {
		if e.PID == pid {
			return true
		}
	}
	return false
}

// SyncParking brings the frozen set in line with the call state. Called on
// call begin/end and on every reconcile tick, so a GPU job started mid-call
// is frozen within one tick.
func (b *Broker) SyncParking(ctx context.Context) {
	if b.Seethis == nil {
		return
	}
	b.parkOp.Lock()
	defer b.parkOp.Unlock()
	now := b.env.now()
	active := b.CallActive()
	b.pmu.Lock()
	if !active {
		b.episode = time.Time{}
		b.capped = false
		b.pmu.Unlock()
		b.resumeReady(ctx)
		return
	}
	if b.episode.IsZero() {
		b.episode = now
	}
	capped := b.capped
	over := now.Sub(b.episode) > time.Duration(b.Cfg.Park.MaxS)*time.Second
	if over && !capped {
		b.capped = true
	}
	b.pmu.Unlock()
	if capped {
		return
	}
	if over {
		log.Printf("park: !!! CAP: a call has looked active for more than %ds; resuming everything anyway "+
			"and parking nothing more until the call state clears. Check calld /health (voice_legs, inbound.inCall) and leases.",
			b.Cfg.Park.MaxS)
		b.note(fmt.Sprintf("%s CAP: call active > %ds, resumed all", now.Format("15:04:05"), b.Cfg.Park.MaxS))
		b.resumeAll(ctx, "cap reached")
		return
	}
	b.parkOthers(ctx)
}

func (b *Broker) parkOthers(ctx context.Context) {
	procs, err := b.env.gpuProcs(ctx)
	if err != nil {
		return
	}
	turboProf, turboPID := b.Turbo.Running()
	pids := make([]int, 0, len(procs))
	for pid := range procs {
		pids = append(pids, pid)
	}
	sort.Slice(pids, func(i, j int) bool { return procs[pids[i]] > procs[pids[j]] })
	for _, pid := range pids {
		mib := procs[pid]
		if mib <= 0 || b.isParked(pid) {
			continue
		}
		if t, ok := b.parkFailed[pid]; ok && b.env.now().Sub(t) < time.Minute {
			continue
		}
		kind := "foreign"
		if pid == turboPID {
			b.mu.Lock()
			busy := b.inflight["turbo:"+turboProf] > 0
			b.mu.Unlock()
			if !b.Cfg.Park.Turbo || !busy {
				continue // idle: the call plan stops it, which frees everything
			}
			kind = "turbo"
		} else if why := b.notParkable(pid, mib); why != "" {
			continue
		}
		b.parkOne(ctx, pid, kind, mib, "call", 0)
	}
}

// notParkable says why pid must be left alone, or "".
func (b *Broker) notParkable(pid, mib int) string {
	if pid == os.Getpid() {
		return "self"
	}
	if mib < b.Cfg.Park.MinMiB {
		return fmt.Sprintf("%d MiB is below min_mib", mib)
	}
	pi, ok := b.env.proc(pid)
	if !ok {
		return "gone"
	}
	if pi.UID != os.Getuid() {
		return "another user's process"
	}
	for _, u := range b.Cfg.Park.NeverUnits {
		if pi.Unit == u {
			return "call or broker unit " + u
		}
	}
	exe := filepath.Base(strings.Fields(pi.Cmd + " x")[0])
	for _, e := range b.Cfg.Park.NeverExe {
		if exe == e {
			return "never_exe " + e
		}
	}
	return ""
}

// chooseMode picks RAM or disk, or refuses (skip) when neither is safe.
//
// Measured 2026-12-21 on the live harness: with swap full, a RAM checkpoint of
// a 1.5 GB job ran into a global OOM, the driver call failed after 40 s and the
// job was SIGKILLed. Parking is only worth doing if the job survives it, so:
//   - Disk only for a process nobody waits on (parent is PID 1 or the systemd
//     manager). A CRIU dump ends the original process even when it succeeds,
//     so a waiting parent (a shell, a `gpu-share run` wrapper) sees its child
//     die and acts on it.
//   - A park for a lease or LLM load (not a call) is RAM only, and only with
//     ram_margin_mib to spare: a lease can wait, the victim's work cannot be
//     redone. A call may use the bare VRAM size, as before.
func (b *Broker) chooseMode(pid, mib int, kind, forWhom string) (disk, skip bool, why string) {
	forCall := forWhom == "call" || forWhom == ""
	head := b.env.headroom()
	roomy := head >= mib+b.Cfg.Park.RAMMarginMiB
	orphan := b.reaped(pid)
	switch {
	case kind == "turbo":
		// A dumped llama-server child looks like a crash to the broker.
		return false, false, "turbo is always parked in RAM"
	case !forCall && !roomy:
		return false, true, fmt.Sprintf("RAM headroom %d MiB < %d MiB + %d margin; a lease does not risk the job", head, mib, b.Cfg.Park.RAMMarginMiB)
	case !forCall:
		return false, false, fmt.Sprintf("lease park: RAM headroom %d MiB holds %d MiB + %d margin", head, mib, b.Cfg.Park.RAMMarginMiB)
	case b.Cfg.Park.Mode == "ram":
		return false, false, "mode=ram"
	case b.Cfg.Park.Mode == "disk" && orphan:
		return true, false, "mode=disk"
	case roomy:
		return false, false, fmt.Sprintf("RAM headroom %d MiB holds %d MiB + %d margin", head, mib, b.Cfg.Park.RAMMarginMiB)
	case orphan:
		return true, false, fmt.Sprintf("RAM headroom %d MiB < %d MiB + %d margin", head, mib, b.Cfg.Park.RAMMarginMiB)
	case head >= mib:
		return false, false, fmt.Sprintf("!!! RAM MARGIN SHORT: parent waits on it, so no disk; RAM headroom %d MiB holds the bare %d MiB "+
			"but not the %d MiB margin; a call wins, but an OOM kill of this job from here on is this park's doing", head, mib, b.Cfg.Park.RAMMarginMiB)
	}
	return false, true, fmt.Sprintf("parent waits on it (no disk) and RAM headroom %d MiB < %d MiB", head, mib)
}

// reaped: the process's parent is PID 1 or a systemd manager, so nothing
// waits on it. A unit's main process is the exception systemd itself waits on:
// it would see the dump as an exit and, with Restart=, start a second copy that
// collides with the restore. parkOne hands such a pid to `seethis --unit`,
// which sets a runtime Restart=no drop-in for the dump and restores through
// the unit's own ExecStart, so systemd tracks it again.
func (b *Broker) reaped(pid int) bool {
	pp := b.env.ppid(pid)
	if pp <= 1 {
		return true
	}
	pi, ok := b.env.proc(pp)
	return ok && strings.HasPrefix(filepath.Base(strings.Fields(pi.Cmd + " x")[0]), "systemd")
}

func (b *Broker) parkOne(ctx context.Context, pid int, kind string, mib int, forWhom string, prio int) {
	disk, skip, why := b.chooseMode(pid, mib, kind, forWhom)
	pi, _ := b.env.proc(pid)
	if skip {
		msg := fmt.Sprintf("%s park %s pid %d (%d MiB) SKIPPED: %s", b.env.now().Format("15:04:05"), kind, pid, mib, why)
		log.Print("park: " + msg)
		b.pmu.Lock()
		b.parkFailed[pid] = b.env.now()
		b.pmu.Unlock()
		b.note(msg)
		return
	}
	unit := ""
	if disk && strings.HasSuffix(pi.Unit, ".service") && b.env.mainPID(pi.Unit) == pid {
		// Hibernate the unit, so seethis stops systemd restarting it.
		unit = pi.Unit
	}
	e := parkEntry{PID: pid, Kind: kind, MiB: mib, Cmd: pi.Cmd, At: b.env.now(), Mode: "ram", For: forWhom, Prio: prio}
	if strings.HasPrefix(why, "!!!") {
		e.Warn = why
	}
	if disk {
		e.Mode = "disk"
	}
	b.pmu.Lock()
	b.parked = append(b.parked, e) // intent first: a crash from here on is recoverable
	b.saveParkedLocked()
	b.pmu.Unlock()

	r, err := b.Seethis.Park(ctx, pid, unit, disk)
	if err != nil && disk && kind != "turbo" && b.env.headroom() >= mib { // disk is call-only, and a call may use the bare size
		log.Printf("park: hibernate pid %d failed (%v); trying RAM park", pid, err)
		e.Mode = "ram"
		r, err = b.Seethis.Park(ctx, pid, "", false)
	}
	b.pmu.Lock()
	for i := range b.parked {
		if b.parked[i].PID == pid && b.parked[i].ID == "" {
			if err != nil {
				b.parked = append(b.parked[:i], b.parked[i+1:]...)
			} else {
				b.parked[i].ID = r.ID
				b.parked[i].Mode = e.Mode
			}
			break
		}
	}
	if err != nil {
		b.parkFailed[pid] = b.env.now()
	}
	b.saveParkedLocked()
	b.pmu.Unlock() // before noteLocked: Status takes b.mu then b.pmu
	if err != nil {
		msg := fmt.Sprintf("%s park %s pid %d (%d MiB) FAILED: %v", b.env.now().Format("15:04:05"), kind, pid, mib, err)
		log.Print("park: " + msg)
		b.note(msg)
		return
	}
	msg := fmt.Sprintf("%s park %s pid %d (%d MiB, %s) via %s in %d ms: %s [%s]",
		b.env.now().Format("15:04:05"), kind, pid, mib, short(pi.Cmd), e.Mode, r.OutMS, forLabel(forWhom), why)
	log.Print("park: " + msg)
	b.note(msg)
}

func forLabel(f string) string {
	if f == "call" || f == "" {
		return "live call"
	}
	return f
}

// resumeReady runs when no call is up. What a call froze comes back at once,
// as before leases. What a higher-class lease or LLM load froze comes back
// when its VRAM fits again, highest class first, and never while a lease is
// waiting or a load is being admitted (the room may be spoken for). The grace
// after the last grant covers a load that has not allocated yet.
func (b *Broker) resumeReady(ctx context.Context) {
	b.pmu.Lock()
	es := append([]parkEntry(nil), b.parked...)
	b.pmu.Unlock()
	var now, later []parkEntry
	for _, e := range es {
		if e.For == "call" || e.For == "" {
			now = append(now, e)
		} else {
			later = append(later, e)
		}
	}
	if len(now) > 0 {
		b.resumeEntries(ctx, now, "call ended")
	}
	if len(later) == 0 {
		return
	}
	b.mu.Lock()
	busy := len(b.waiting) > 0
	recent := b.env.now().Sub(b.lastAdmit) < time.Duration(b.Cfg.Lease.ResumeGraceS)*time.Second
	b.mu.Unlock()
	if busy || recent || !b.loadMu.TryLock() {
		return
	}
	defer b.loadMu.Unlock()
	g, err := b.env.gpu(ctx)
	if err != nil {
		return
	}
	sort.SliceStable(later, func(i, j int) bool {
		if later[i].Prio != later[j].Prio {
			return later[i].Prio > later[j].Prio
		}
		return later[i].At.Before(later[j].At)
	})
	free := g.FreeMiB() - b.Cfg.MarginMiB - b.pendingMiB(nil)
	var go_ []parkEntry
	for _, e := range later {
		if e.MiB > free {
			break // keep the order: a bigger, higher-class job is not overtaken
		}
		free -= e.MiB
		go_ = append(go_, e)
	}
	if len(go_) > 0 {
		b.resumeEntries(ctx, go_, "its VRAM fits again")
	}
}

func (b *Broker) resumeAll(ctx context.Context, why string) {
	b.pmu.Lock()
	es := append([]parkEntry(nil), b.parked...)
	b.pmu.Unlock()
	b.resumeEntries(ctx, es, why)
}

func (b *Broker) resumeEntries(ctx context.Context, es []parkEntry, why string) {
	if len(es) == 0 {
		return
	}
	var live []ParkRec
	liveOK := false
	for _, e := range es {
		if e.ID == "" {
			continue // a park still in flight; it lands on the next sync
		}
		r, err := b.Seethis.Resume(ctx, e.ID)
		drop := err == nil
		msg := ""
		if err == nil {
			msg = fmt.Sprintf("%s resume %s pid %d (%s) in %d ms: %s", b.env.now().Format("15:04:05"), e.Kind, e.PID, e.Mode, r.BackMS, why)
		} else {
			if !liveOK {
				live, _ = b.Seethis.Live(ctx)
				liveOK = true
			}
			lr, still := findLive(live, e)
			switch {
			case !still:
				drop = true
				msg = fmt.Sprintf("%s resume %s pid %d: no longer frozen in seethis (%v); dropping", b.env.now().Format("15:04:05"), e.Kind, e.PID, err)
			case lr.Warning != "":
				drop = true
				msg = fmt.Sprintf("%s resume %s pid %d LOST: %s; dropping", b.env.now().Format("15:04:05"), e.Kind, e.PID, lr.Warning)
			default:
				msg = fmt.Sprintf("%s resume %s pid %d FAILED, will retry: %v", b.env.now().Format("15:04:05"), e.Kind, e.PID, err)
			}
		}
		b.pmu.Lock()
		for i := range b.parked {
			if b.parked[i].ID == e.ID {
				if drop {
					b.parked = append(b.parked[:i], b.parked[i+1:]...)
				} else {
					b.parked[i].fails++
					if b.parked[i].fails%12 != 1 {
						msg = "" // retried every tick; log once a minute
					}
				}
				break
			}
		}
		b.saveParkedLocked()
		b.pmu.Unlock()
		if msg != "" {
			log.Print("park: " + msg)
			b.note(msg)
		}
	}
	b.pmu.Lock()
	b.parkFailed = map[int]time.Time{}
	b.pmu.Unlock()
	// A request held because its llama-server was frozen re-plans on this:
	// CallEnd's own wake comes before the thaw, so it would otherwise wait
	// out hold_s and get a 503.
	b.mu.Lock()
	b.wakeCallWaitersLocked()
	b.mu.Unlock()
}

// Startup re-adopts frozen processes and reads the call state once, so the
// first SyncParking does not thaw jobs in the middle of a call the new broker
// has not heard about yet.
func (b *Broker) Startup(ctx context.Context) {
	b.LoadParked(ctx)
	b.loadLearned()
	b.pollCallHealth(ctx)
}

// ResumeOnShutdown thaws everything when the broker stops cleanly, so that
// stopping or removing gpu-share never leaves a job frozen with nobody to
// thaw it. A restart mid-call re-parks within one reconcile tick.
func (b *Broker) ResumeOnShutdown(ctx context.Context) {
	if b.Seethis == nil {
		return
	}
	b.parkOp.Lock()
	defer b.parkOp.Unlock()
	b.resumeAll(ctx, "broker stopping")
}

func (b *Broker) ParkedStatus() []parkEntry {
	b.pmu.Lock()
	defer b.pmu.Unlock()
	return append([]parkEntry(nil), b.parked...)
}

// noteLocked appends to recent_evictions. Takes b.mu itself, so never call it holding b.pmu.
func (b *Broker) note(msg string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.lastEvict = append(b.lastEvict, msg)
	if len(b.lastEvict) > 20 {
		b.lastEvict = b.lastEvict[len(b.lastEvict)-20:]
	}
}

func short(s string) string {
	if len(s) > 60 {
		return s[:60] + "…"
	}
	return s
}

// --- reading the machine ---

func readProc(pid int) (procInfo, bool) {
	var pi procInfo
	st, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid))
	if err != nil {
		return pi, false
	}
	pi.UID = -1
	for _, l := range strings.Split(string(st), "\n") {
		if f := strings.Fields(l); len(f) > 1 && f[0] == "Uid:" {
			pi.UID, _ = strconv.Atoi(f[1])
		}
	}
	if cg, err := os.ReadFile(fmt.Sprintf("/proc/%d/cgroup", pid)); err == nil {
		pi.Unit = unitFromCgroup(string(cg))
	}
	if c, err := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid)); err == nil {
		pi.Cmd = strings.TrimSpace(strings.ReplaceAll(string(c), "\x00", " "))
	}
	return pi, true
}

// unitFromCgroup takes the innermost .service or .scope from a cgroup v2 line
// such as 0::/user.slice/user-1000.slice/user@1000.service/app.slice/cvoiced.service.
func unitFromCgroup(cg string) string {
	for _, line := range strings.Split(strings.TrimSpace(cg), "\n") {
		if !strings.HasPrefix(line, "0::") {
			continue
		}
		parts := strings.Split(strings.TrimPrefix(line, "0::"), "/")
		for i := len(parts) - 1; i >= 0; i-- {
			p := parts[i]
			if strings.HasPrefix(p, "user@") {
				break // the user manager itself, not a unit of interest
			}
			if strings.HasSuffix(p, ".service") || strings.HasSuffix(p, ".scope") {
				return p
			}
		}
	}
	return ""
}

func memHeadroomMiB() int {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0
	}
	defer f.Close()
	kb := map[string]int{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fs := strings.Fields(sc.Text())
		if len(fs) >= 2 {
			n, _ := strconv.Atoi(fs[1])
			kb[strings.TrimSuffix(fs[0], ":")] = n
		}
	}
	return (kb["MemAvailable"] + kb["SwapFree"]) / 1024
}

func userUnitMainPID(unit string) int {
	out, err := exec.Command("systemctl", "--user", "show", "-p", "MainPID", "--value", unit).Output()
	if err != nil {
		return 0
	}
	n, _ := strconv.Atoi(strings.TrimSpace(string(out)))
	return n
}
