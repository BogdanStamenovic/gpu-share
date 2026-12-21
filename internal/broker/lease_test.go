package broker

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

const (
	pidRun    = 5001 // `gpu-share run` wrapper holding a batch lease
	pidWorker = 5002 // its CUDA worker child
	pidImg    = 5003 // an interactive job (local-image)
	pidBatch2 = 5004
)

func leaseBroker(t *testing.T, gpu map[int]int) (*Broker, *fakeSeethis, *clock) {
	t.Helper()
	f := newFake(gpu)
	f.ppids[pidWorker] = pidRun
	ck := &clock{time.Unix(1_800_000_000, 0)}
	b := testBroker(t, f, t.TempDir(), ck)
	proc := b.env.proc
	b.env.proc = func(pid int) (procInfo, bool) {
		switch pid {
		case pidRun, pidWorker, pidImg, pidBatch2:
			return procInfo{UID: os.Getuid(), Unit: "tmux-spawn-l.scope", Cmd: "python job.py"}, true
		}
		return proc(pid)
	}
	return b, f, ck
}

func tenant(ts []Tenant, kind string) *Tenant {
	for i := range ts {
		if ts[i].Kind == kind {
			return &ts[i]
		}
	}
	return nil
}

func TestLeaseGrantedAndChildVRAMAttributed(t *testing.T) {
	b, f, _ := leaseBroker(t, map[int]int{})
	ctx := context.Background()
	g, err := b.Lease(ctx, LeaseReq{Name: "news-clips", MiB: 1600, Class: "batch", PID: pidRun})
	if err != nil || g.ID == "" {
		t.Fatalf("grant: %+v %v", g, err)
	}
	f.mu.Lock()
	f.gpu[pidWorker] = 1700 // the worker child loads, a bit more than asked
	f.mu.Unlock()
	_, ts, _ := b.Snapshot(ctx)
	lt := tenant(ts, "lease")
	if lt == nil || lt.MiB != 1700 || lt.Lease != g.ID || tenant(ts, "unleased") != nil {
		t.Fatalf("worker not attributed to its lease: %+v", ts)
	}
	// The process exits: the lease is reaped and the peak is learned.
	f.mu.Lock()
	f.dead[pidRun] = true
	delete(f.gpu, pidWorker)
	f.mu.Unlock()
	b.reapLeases()
	if st := b.Status(ctx); len(st["leases"].([]*jobLease)) != 0 {
		t.Fatalf("lease not reaped: %+v", st["leases"])
	}
	if b.leaseNeed(LeaseReq{Name: "news-clips", MiB: 1600}) != 1870 {
		t.Fatalf("peak not learned")
	}
	if b.leaseNeed(LeaseReq{Name: "news-clips", MiB: 9000}) != 1870 {
		t.Fatalf("a measured peak must beat an overestimate")
	}
	b2 := New(b.Cfg)
	b2.loadLearned()
	if b2.leaseNeed(LeaseReq{Name: "news-clips", MiB: 1600}) != 1870 {
		t.Fatalf("learned figure not persisted")
	}
}

// An interactive lease parks a batch job to make room; the job comes back
// once the interactive one is gone and the grace has passed.
func TestHigherClassParksLowerAndItResumes(t *testing.T) {
	b, f, ck := leaseBroker(t, map[int]int{})
	ctx := context.Background()
	if _, err := b.Lease(ctx, LeaseReq{Name: "train", MiB: 5000, Class: "batch", PID: pidRun}); err != nil {
		t.Fatal(err)
	}
	f.mu.Lock()
	f.gpu[pidWorker] = 5000
	f.mu.Unlock()
	ck.t = ck.t.Add(time.Minute)

	g, err := b.Lease(ctx, LeaseReq{Name: "local-image", MiB: 6000, Class: "interactive", PID: pidImg})
	if err != nil {
		t.Fatalf("interactive held: %v", err)
	}
	if _, on := f.gpu[pidWorker]; on {
		t.Fatalf("batch worker not parked; calls %v", f.calls)
	}
	ps := b.ParkedStatus()
	if len(ps) != 1 || ps[0].PID != pidWorker || ps[0].For != "a higher-class lease" && ps[0].For == "call" {
		t.Fatalf("parked = %+v", ps)
	}
	f.mu.Lock()
	f.gpu[pidImg] = 6000
	f.mu.Unlock()
	b.SyncParking(ctx) // no call: must not thaw while the interactive job holds the room
	if _, on := f.gpu[pidWorker]; on {
		t.Fatalf("thawed while the room is taken")
	}

	f.mu.Lock()
	f.dead[pidImg] = true
	delete(f.gpu, pidImg)
	f.mu.Unlock()
	b.reapLeases()
	b.SyncParking(ctx) // within resume grace of the last grant: still parked
	if _, on := f.gpu[pidWorker]; on {
		t.Fatalf("thawed inside the resume grace")
	}
	ck.t = ck.t.Add(time.Minute)
	b.SyncParking(ctx)
	if f.gpu[pidWorker] != 5000 || len(b.ParkedStatus()) != 0 {
		t.Fatalf("batch job not resumed: gpu %v parked %+v (grant %s)", f.gpu, b.ParkedStatus(), g.ID)
	}
}

func TestEqualClassWaitsNeverPreempts(t *testing.T) {
	b, f, _ := leaseBroker(t, map[int]int{})
	ctx := context.Background()
	if _, err := b.Lease(ctx, LeaseReq{Name: "a", MiB: 5000, Class: "batch", PID: pidRun}); err != nil {
		t.Fatal(err)
	}
	f.mu.Lock()
	f.gpu[pidWorker] = 5000
	f.mu.Unlock()
	t0 := time.Now()
	_, err := b.Lease(ctx, LeaseReq{Name: "b", MiB: 5000, Class: "batch", PID: pidBatch2, WaitS: 1})
	var h *HeldError
	if !errors.As(err, &h) {
		t.Fatalf("want HeldError, got %v", err)
	}
	if time.Since(t0) < 900*time.Millisecond || len(f.calls) != 0 {
		t.Fatalf("returned early or preempted: %v %v", time.Since(t0), f.calls)
	}
}

func TestUnleasedYieldsOnlyToConfiguredClass(t *testing.T) {
	b, _, _ := leaseBroker(t, map[int]int{pidJob: 5000})
	ctx := context.Background()
	g, ts, _ := b.Snapshot(ctx)
	u := tenant(ts, "unleased")
	if u == nil || u.Prio != Classes["interactive"]-1 {
		t.Fatalf("unleased tenant: %+v", ts)
	}
	in := PlanIn{TotalMiB: g.TotalMiB, UsedMiB: g.UsedMiB, MarginMiB: 300, Tenants: ts, NeedMiB: 6000}
	if p := MakePlan(in); len(p.Actions) != 0 || !p.Short {
		t.Fatalf("an LLM load may not freeze an unleased job by default: %+v", p)
	}
	in.ReqPrio = Classes["interactive"]
	if p := MakePlan(in); len(p.Actions) != 1 || p.Actions[0].Evict.Kind != "unleased" {
		t.Fatalf("interactive must reclaim the unleased job: %+v", p)
	}
	b.Cfg.Lease.UnleasedYieldsTo = "llm"
	_, ts, _ = b.Snapshot(ctx)
	in.Tenants, in.ReqPrio = ts, 0
	if p := MakePlan(in); len(p.Actions) != 1 {
		t.Fatalf("with unleased_yields_to=llm an LLM load reclaims it: %+v", p)
	}
}

func TestLLMLoadParksBatchLeaseButNotInteractive(t *testing.T) {
	ts := []Tenant{
		{Kind: "lease", Name: "train", MiB: 4000, Prio: Classes["batch"], Reclaim: "park"},
		{Kind: "lease", Name: "img", MiB: 3000, Prio: Classes["interactive"], Reclaim: "stop"},
	}
	p := MakePlan(PlanIn{TotalMiB: 8188, UsedMiB: 7000, MarginMiB: 300, Tenants: ts, NeedMiB: 4500})
	if len(p.Actions) != 1 || p.Actions[0].Evict.Name != "train" || p.Short {
		t.Fatalf("plan %+v", p)
	}
	ts[0].Reclaim = "none"
	if p := MakePlan(PlanIn{TotalMiB: 8188, UsedMiB: 7000, MarginMiB: 300, Tenants: ts, NeedMiB: 4500}); len(p.Actions) != 0 {
		t.Fatalf("reclaim none must never be reclaimed: %+v", p)
	}
}

func TestLeaseHeldDuringCall(t *testing.T) {
	b, _, _ := leaseBroker(t, map[int]int{})
	beginCall(b, "c1")
	_, err := b.Lease(context.Background(), LeaseReq{Name: "x", MiB: 500, Class: "interactive", PID: pidImg, WaitS: 1})
	var h *HeldError
	if !errors.As(err, &h) {
		t.Fatalf("a lease must wait out a call, got %v", err)
	}
	// hotlined (never parked) may still take room beside the call's reserve.
	if _, err := b.Lease(context.Background(), LeaseReq{Name: "discord-voice", MiB: 1500, Class: "interactive",
		PID: pidBridge, Reclaim: "none", WaitS: 1}); err != nil {
		t.Fatalf("never-parked lease held during a call: %v", err)
	}
}

// Two leases granted back to back must not both count the same free VRAM.
func TestPendingReservationCounts(t *testing.T) {
	b, _, _ := leaseBroker(t, map[int]int{})
	ctx := context.Background()
	if _, err := b.Lease(ctx, LeaseReq{Name: "a", MiB: 5000, Class: "batch", PID: pidRun}); err != nil {
		t.Fatal(err)
	}
	_, err := b.Lease(ctx, LeaseReq{Name: "b", MiB: 5000, Class: "batch", PID: pidBatch2, WaitS: 1})
	var h *HeldError
	if !errors.As(err, &h) {
		t.Fatalf("second lease must wait for the first's unallocated reservation, got %v", err)
	}
}

func TestLeaseValidation(t *testing.T) {
	b, _, _ := leaseBroker(t, map[int]int{})
	ctx := context.Background()
	for _, r := range []LeaseReq{
		{MiB: 100, PID: 1},
		{Name: "x", PID: 1},
		{Name: "x", MiB: 100, Class: "call", PID: 1},
		{Name: "x", MiB: 100, Reclaim: "yield", PID: 1},
		{Name: "x", MiB: 100},
	} {
		if _, err := b.Lease(ctx, r); err == nil || errors.As(err, new(*HeldError)) {
			t.Fatalf("%+v: want a validation error, got %v", r, err)
		}
	}
}

// 2026-12-21 live run: a lease-driven park under RAM pressure killed the job.
// Now the park is refused, the victim keeps running, and the lease holds.
func TestLeaseParkRefusedWithoutRAMHeadroom(t *testing.T) {
	b, f, ck := leaseBroker(t, map[int]int{})
	ctx := context.Background()
	if _, err := b.Lease(ctx, LeaseReq{Name: "train", MiB: 5000, Class: "batch", PID: pidRun}); err != nil {
		t.Fatal(err)
	}
	f.mu.Lock()
	f.gpu[pidWorker] = 5000
	f.mu.Unlock()
	ck.t = ck.t.Add(time.Minute)
	b.env.headroom = func() int { return 5500 } // < 5000 + 1024 margin
	b.Cfg.LoadWaitS = 1
	_, err := b.Lease(ctx, LeaseReq{Name: "img", MiB: 6000, Class: "interactive", PID: pidImg, WaitS: 2})
	var h *HeldError
	if !errors.As(err, &h) {
		t.Fatalf("want held, got %v", err)
	}
	if f.gpu[pidWorker] != 5000 || len(f.calls) != 0 {
		t.Fatalf("victim touched: gpu %v calls %v", f.gpu, f.calls)
	}
}

// A call may hibernate to disk only a process nobody waits on.
func TestCallDiskOnlyForUnwaitedProcess(t *testing.T) {
	b, f, _ := leaseBroker(t, map[int]int{pidWorker: 1258})
	b.env.headroom = func() int { return 1500 } // holds the bare VRAM, not the margin
	beginCall(b, "c1")
	b.SyncParking(context.Background())
	if len(f.calls) != 1 || f.calls[0] != "park 5002 " {
		t.Fatalf("waited-on child must be RAM-parked, not hibernated: %v", f.calls)
	}
	if ps := b.ParkedStatus(); len(ps) != 1 || !strings.Contains(ps[0].Warn, "RAM MARGIN SHORT") {
		t.Fatalf("margin shortfall not on record: %+v", ps)
	}
	b.CallEnd("c1")
	b.SyncParking(context.Background())
	b.env.headroom = func() int { return 1000 } // not even the bare VRAM: leave it running
	beginCall(b, "c2")
	b.SyncParking(context.Background())
	if len(f.calls) != 2 { // park, resume, and nothing more
		t.Fatalf("calls %v", f.calls)
	}
}

// A unit's main pid is hibernated through `seethis --unit` (Restart=no for the
// dump, restore via the unit), never as a bare pid systemd would restart.
func TestDiskHibernateOfUnitMainGoesThroughUnit(t *testing.T) {
	b, f, _ := leaseBroker(t, map[int]int{pidRun: 1258})
	proc := b.env.proc
	b.env.proc = func(pid int) (procInfo, bool) {
		if pid == pidRun {
			return procInfo{UID: os.Getuid(), Unit: "trainer.service", Cmd: "python train.py"}, true
		}
		return proc(pid)
	}
	b.env.mainPID = func(u string) int {
		if u == "trainer.service" {
			return pidRun
		}
		return 0
	}
	b.env.headroom = func() int { return 1000 } // RAM cannot hold it: disk
	beginCall(b, "c1")
	b.SyncParking(context.Background())
	if len(f.calls) != 1 || f.calls[0] != "hibernate 5001 trainer.service" {
		t.Fatalf("calls %v", f.calls)
	}
}

// The lease and call endpoints can run commands, restart units and freeze
// jobs: only loopback may use them. Proxy paths and status stay open.
func TestMutatingEndpointsLoopbackOnly(t *testing.T) {
	b, _, _ := leaseBroker(t, map[int]int{})
	s, err := NewServer(b)
	if err != nil {
		t.Fatal(err)
	}
	marker := filepath.Join(t.TempDir(), "pwned")
	body := `{"name":"x","mib":100,"class":"interactive","reclaim":"stop","stop_cmd":"touch ` + marker + `"}`
	do := func(remote, path, body string) int {
		req := httptest.NewRequest("POST", path, bytes.NewBufferString(body))
		req.RemoteAddr = remote
		w := httptest.NewRecorder()
		s.ServeHTTP(w, req)
		return w.Code
	}
	for _, remote := range []string{"192.168.1.50:40000", "100.72.2.62:40000", "172.17.0.2:40000", "[fd7a:115c::1]:40000"} {
		for _, p := range []string{"/gpu-share/lease", "/gpu-share/lease/release", "/gpu-share/call/begin", "/gpu-share/call/end"} {
			if c := do(remote, p, body); c != http.StatusForbidden {
				t.Fatalf("%s %s: got %d, want 403", remote, p, c)
			}
		}
	}
	if st := b.Status(context.Background()); len(st["leases"].([]*jobLease)) != 0 || b.CallActive() {
		t.Fatalf("a refused request changed state: %+v", st)
	}
	if _, err := os.Stat(marker); err == nil {
		t.Fatalf("stop_cmd ran")
	}
	req := httptest.NewRequest("GET", "/gpu-share/status", nil)
	req.RemoteAddr = "192.168.1.50:40000"
	w := httptest.NewRecorder()
	s.ServeHTTP(w, req)
	if w.Code != 200 {
		t.Fatalf("status from the LAN: %d", w.Code)
	}
	if c := do("127.0.0.1:40000", "/gpu-share/lease", `{"name":"x","mib":100,"class":"batch","pid":`+strconv.Itoa(pidRun)+`}`); c != 200 {
		t.Fatalf("loopback lease: %d", c)
	}
	if c := do("[::1]:40000", "/gpu-share/call/begin", `{}`); c != 200 {
		t.Fatalf("loopback call begin: %d", c)
	}
}

// An idle reloadable server (ComfyUI) yields to an LLM load like an idle
// ollama model; marked busy, it does not.
func TestIdleReloadableServerYieldsBusyDoesNot(t *testing.T) {
	ts := []Tenant{{Kind: "lease", Name: "local-image", MiB: 2800, Prio: Classes["interactive"], Reclaim: "stop", Reloadable: true}}
	in := PlanIn{TotalMiB: 8188, UsedMiB: 2800, MarginMiB: 300, Tenants: ts, NeedMiB: 7000}
	if p := MakePlan(in); len(p.Actions) != 1 || p.Short {
		t.Fatalf("idle server must yield: %+v", p)
	}
	ts[0].Inflight = 1
	if p := MakePlan(in); len(p.Actions) != 0 || !p.Short {
		t.Fatalf("busy server must not yield to a lower class: %+v", p)
	}
	ts[0].Inflight, ts[0].Reloadable = 0, false
	if p := MakePlan(in); len(p.Actions) != 0 {
		t.Fatalf("a plain interactive lease must not yield to an LLM: %+v", p)
	}
}

func TestBusyMarksCountAndLapse(t *testing.T) {
	b, f, ck := leaseBroker(t, map[int]int{})
	ctx := context.Background()
	g, err := b.Lease(ctx, LeaseReq{Name: "local-image", MiB: 2800, Class: "interactive", PID: pidImg, Reclaim: "stop", Reloadable: true})
	if err != nil {
		t.Fatal(err)
	}
	f.mu.Lock()
	f.gpu[pidImg] = 2800
	f.mu.Unlock()
	busy := func() int {
		_, ts, _ := b.Snapshot(ctx)
		return tenant(ts, "lease").Inflight
	}
	b.LeaseBusy(g.ID, true)
	b.LeaseBusy(g.ID, true)
	b.LeaseBusy(g.ID, false)
	if busy() != 1 {
		t.Fatalf("busy = %d, want 1", busy())
	}
	ck.t = ck.t.Add(busyTTL + time.Second) // the client died mid-request
	if busy() != 0 {
		t.Fatalf("a stale busy mark must lapse")
	}
	if _, err := b.Lease(ctx, LeaseReq{Name: "x", MiB: 100, PID: pidRun, Reclaim: "park", Reloadable: true}); err == nil {
		t.Fatalf("reloadable with park must be refused")
	}
}

// A learned peak + 10% above the card must still be grantable.
func TestNeedCappedAtCard(t *testing.T) {
	b, _, _ := leaseBroker(t, map[int]int{})
	b.learnedJob["local-image"] = 7500
	g, err := b.Lease(context.Background(), LeaseReq{Name: "local-image", MiB: 7400, Class: "interactive", PID: pidImg, WaitS: 1})
	if err != nil || g.NeedMiB != 8188-300 {
		t.Fatalf("grant %+v err %v", g, err)
	}
}

// reclaim "stop" runs stop_cmd and ends the lease; the server leases again
// when it next starts.
func TestReclaimStopRunsStopCmdAndReleases(t *testing.T) {
	b, _, _ := leaseBroker(t, map[int]int{})
	ctx := context.Background()
	marker := filepath.Join(t.TempDir(), "stopped")
	g, err := b.Lease(ctx, LeaseReq{Name: "srv", MiB: 100, Class: "batch", PID: pidImg, Reclaim: "stop", StopCmd: "touch " + marker})
	if err != nil {
		t.Fatal(err)
	}
	how, err := b.reclaimJob(ctx, Tenant{Kind: "lease", Lease: g.ID, Reclaim: "stop"}, "test")
	if err != nil || how != "stop" {
		t.Fatalf("%s %v", how, err)
	}
	if _, err := os.Stat(marker); err != nil {
		t.Fatalf("stop_cmd did not run")
	}
	if st := b.Status(ctx); len(st["leases"].([]*jobLease)) != 0 {
		t.Fatalf("stopped lease not released")
	}
}
