package broker

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"sync"
	"testing"
	"time"
)

// fakeSeethis freezes pretend processes: a parked PID disappears from the
// fake GPU, a resumed one comes back.
type fakeSeethis struct {
	mu       sync.Mutex
	gpu      map[int]int // the fake nvidia-smi: pid -> MiB
	recs     map[string]*ParkRec
	n        int
	failDisk bool
	dead     map[int]bool // processes that died (while frozen, or a leased pid exiting)
	ppids    map[int]int  // pid -> parent, for lease process-tree attribution
	calls    []string
}

func newFake(gpu map[int]int) *fakeSeethis {
	return &fakeSeethis{gpu: gpu, recs: map[string]*ParkRec{}, dead: map[int]bool{}, ppids: map[int]int{}}
}

func (f *fakeSeethis) Park(_ context.Context, pid int, unit string, disk bool) (ParkRec, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	verb := "park"
	mode := "ram"
	if disk {
		verb, mode = "hibernate", "disk"
	}
	f.calls = append(f.calls, fmt.Sprintf("%s %d %s", verb, pid, unit))
	if disk && f.failDisk {
		return ParkRec{}, fmt.Errorf("criu dump: external pipe")
	}
	f.n++
	r := &ParkRec{ID: fmt.Sprintf("r%d-%d", f.n, pid), PID: pid, Mode: mode, State: "parked", VRAMMiB: f.gpu[pid], OutMS: 500}
	if disk {
		r.State = "hibernated"
	}
	f.recs[r.ID] = r
	delete(f.gpu, pid)
	return *r, nil
}

func (f *fakeSeethis) Resume(_ context.Context, id string) (ParkRec, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, "resume "+id)
	r, ok := f.recs[id]
	if !ok || (r.State != "parked" && r.State != "hibernated") {
		return ParkRec{}, fmt.Errorf("nothing to resume")
	}
	if f.dead[r.PID] {
		return ParkRec{}, fmt.Errorf("parked process %d is gone", r.PID)
	}
	r.State = "resumed"
	r.BackMS = 300
	f.gpu[r.PID] = r.VRAMMiB
	return *r, nil
}

func (f *fakeSeethis) Live(context.Context) ([]ParkRec, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []ParkRec
	for _, r := range f.recs {
		if r.State == "parked" || r.State == "hibernated" {
			c := *r
			if f.dead[r.PID] {
				c.Warning = "a parked process died; its GPU state is lost"
			}
			out = append(out, c)
		}
	}
	return out, nil
}

// gpuState is the fake nvidia-smi as a whole card: 8188 MiB, used = sum of procs.
func (f *fakeSeethis) gpuState(ctx context.Context) (GPU, error) {
	p, _ := f.procs(ctx)
	g := GPU{TotalMiB: 8188, Procs: p}
	for _, m := range p {
		g.UsedMiB += m
	}
	return g, nil
}

func (f *fakeSeethis) parent(pid int) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.ppids[pid]
}

func (f *fakeSeethis) isDead(pid int) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.dead[pid]
}

func (f *fakeSeethis) procs(context.Context) (map[int]int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	m := map[int]int{}
	for k, v := range f.gpu {
		m[k] = v
	}
	return m, nil
}

const (
	pidJob    = 4001 // his training job: foreign, parkable
	pidCvoice = 4002 // cvoiced.service: the call's own
	pidCalld  = 4003 // hotline-calld (Whisper)
	pidOther  = 4004 // another user's process
	pidChrome = 4005 // a browser's GPU process: same uid, foreign, never frozen
	pidTiny   = 4006 // below min_mib
	pidBridge = 4007 // hotlined with Discord-voice Whisper loaded
)

type clock struct{ t time.Time }

func (c *clock) now() time.Time { return c.t }

func testBroker(t *testing.T, f *fakeSeethis, dir string, ck *clock) *Broker {
	t.Helper()
	cfg := Default()
	cfg.StateDir = dir
	cfg.Call.HealthURL = ""
	cfg.Park.MaxS = 600
	cfg.Ollama = "http://127.0.0.1:1" // hermetic: no real ollama or cvoiced
	cfg.Cvoice.URL = "http://127.0.0.1:1"
	cfg.Cvoice.Unit = "gpu-share-test-nonexistent.service"
	b := New(cfg)
	b.Seethis = f
	// Background call passes write parked.json; let them finish before TempDir cleanup.
	t.Cleanup(b.bg.Wait)
	units := map[int]procInfo{
		pidJob:    {UID: os.Getuid(), Unit: "tmux-spawn-x.scope", Cmd: "python train.py"},
		pidCvoice: {UID: os.Getuid(), Unit: "cvoiced.service", Cmd: "cvoiced"},
		pidCalld:  {UID: os.Getuid(), Unit: "hotline-calld.service", Cmd: "hotline-calld"},
		pidOther:  {UID: os.Getuid() + 1, Unit: "x.service", Cmd: "someone else"},
		pidChrome: {UID: os.Getuid(), Unit: "tmux-spawn-y.scope", Cmd: "/opt/google/chrome/chrome --type=gpu-process"},
		pidTiny:   {UID: os.Getuid(), Unit: "tmux-spawn-z.scope", Cmd: "python tiny.py"},
		pidBridge: {UID: os.Getuid(), Unit: "hotlined.service", Cmd: "hotlined"},
	}
	b.env = parkEnv{
		gpuProcs: f.procs,
		proc:     func(pid int) (procInfo, bool) { p, ok := units[pid]; return p, ok },
		headroom: func() int { return 16000 },
		mainPID:  func(string) int { return 0 },
		now:      ck.now,
		gpu:      f.gpuState,
		ppid:     func(pid int) int { return f.parent(pid) },
		alive:    func(pid int) bool { return !f.isDead(pid) },
	}
	return b
}

// beginCall takes a lease the way CallBegin does, without its background
// eviction pass, which would reach the real nvidia-smi, ollama and cvoiced.
func beginCall(b *Broker, id string) {
	b.mu.Lock()
	b.leases[id] = time.Now().Add(time.Hour)
	b.wakeCallWaitersLocked()
	b.mu.Unlock()
}

func gpuSet() map[int]int {
	return map[int]int{pidJob: 1258, pidCvoice: 2400, pidCalld: 1900, pidOther: 500, pidChrome: 900, pidTiny: 100, pidBridge: 1500}
}

func TestCallParksOnlyOtherUsersAndResumesAfter(t *testing.T) {
	f := newFake(gpuSet())
	ck := &clock{time.Unix(1_800_000_000, 0)}
	b := testBroker(t, f, t.TempDir(), ck)
	ctx := context.Background()

	beginCall(b, "c1")
	b.SyncParking(ctx) // what the background onCallStart does first
	if _, ok := f.gpu[pidJob]; ok {
		t.Fatalf("job still on the GPU during the call; calls: %v", f.calls)
	}
	for _, pid := range []int{pidCvoice, pidCalld, pidOther, pidChrome, pidTiny, pidBridge} {
		if _, ok := f.gpu[pid]; !ok {
			t.Fatalf("pid %d was frozen but must never be", pid)
		}
	}
	if got := b.ParkedStatus(); len(got) != 1 || got[0].Mode != "ram" || got[0].ID == "" {
		t.Fatalf("owned = %+v", got)
	}
	b.SyncParking(ctx) // a second tick must not park again
	if len(f.calls) != 1 {
		t.Fatalf("calls = %v", f.calls)
	}

	b.CallEnd("c1")
	b.SyncParking(ctx)
	if f.gpu[pidJob] != 1258 {
		t.Fatalf("job not resumed; calls: %v", f.calls)
	}
	if len(b.ParkedStatus()) != 0 {
		t.Fatalf("still owned: %+v", b.ParkedStatus())
	}
}

// The 2026-12-20 trap: calld's active_calls stays 1 after an answered outbound
// call ends. Parking keyed on it would freeze his jobs forever.
func TestStaleActiveCallsIsNotACall(t *testing.T) {
	var mu sync.Mutex
	body := map[string]any{"active_calls": 1, "voice_legs": 0, "inbound": map[string]any{"inCall": false}}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		json.NewEncoder(w).Encode(body)
	}))
	defer srv.Close()

	f := newFake(gpuSet())
	ck := &clock{time.Unix(1_800_000_000, 0)}
	b := testBroker(t, f, t.TempDir(), ck)
	b.Cfg.Call.HealthURL = srv.URL
	ctx := context.Background()

	b.pollCallHealth(ctx)
	b.SyncParking(ctx)
	if b.CallActive() || len(f.calls) != 0 {
		t.Fatalf("stale active_calls=1 counted as a call (active=%v, calls=%v)", b.CallActive(), f.calls)
	}

	// A real call: voice_legs goes to 1. Without any lease, health alone parks.
	mu.Lock()
	body["voice_legs"] = 1
	mu.Unlock()
	b.pollCallHealth(ctx)
	b.SyncParking(ctx)
	if !b.CallActive() || len(b.ParkedStatus()) != 1 {
		t.Fatalf("voice_legs=1 did not park (active=%v, owned=%v)", b.CallActive(), b.ParkedStatus())
	}

	// Call over, but active_calls stays stuck at 1: the job must come back.
	mu.Lock()
	body["voice_legs"] = 0
	mu.Unlock()
	b.pollCallHealth(ctx)
	b.SyncParking(ctx)
	if b.CallActive() || f.gpu[pidJob] == 0 || len(b.ParkedStatus()) != 0 {
		t.Fatalf("job left frozen with stale active_calls (active=%v, owned=%v)", b.CallActive(), b.ParkedStatus())
	}

	// inbound.inCall alone also counts.
	mu.Lock()
	body["inbound"] = map[string]any{"inCall": true}
	mu.Unlock()
	b.pollCallHealth(ctx)
	if !b.CallActive() {
		t.Fatal("inbound.inCall=true not treated as a call")
	}
}

func TestCapResumesEverythingAndStopsParking(t *testing.T) {
	f := newFake(gpuSet())
	ck := &clock{time.Unix(1_800_000_000, 0)}
	b := testBroker(t, f, t.TempDir(), ck)
	ctx := context.Background()

	beginCall(b, "stuck")
	b.SyncParking(ctx)
	if len(b.ParkedStatus()) != 1 {
		t.Fatal("not parked")
	}
	// The lease would expire; keep the call looking active through health.
	b.mu.Lock()
	b.healthIn = true
	b.mu.Unlock()
	ck.t = ck.t.Add(601 * time.Second)
	b.SyncParking(ctx)
	if len(b.ParkedStatus()) != 0 || f.gpu[pidJob] == 0 {
		t.Fatalf("cap did not resume: owned=%v", b.ParkedStatus())
	}
	ck.t = ck.t.Add(5 * time.Second)
	b.SyncParking(ctx)
	if _, ok := f.gpu[pidJob]; !ok {
		t.Fatal("re-parked after the cap within the same episode")
	}
	// Once the call clears, the next call parks again.
	b.mu.Lock()
	b.healthIn = false
	b.leases = map[string]time.Time{}
	b.mu.Unlock()
	b.SyncParking(ctx)
	beginCall(b, "next")
	b.SyncParking(ctx)
	if len(b.ParkedStatus()) != 1 {
		t.Fatalf("a new call after the cap did not park: %v", f.calls)
	}
}

// The broker dies between park and resume. The next broker finds what it
// owned through parked.json + seethis status, and thaws it once no call is up.
func TestCrashBetweenParkAndResume(t *testing.T) {
	f := newFake(gpuSet())
	ck := &clock{time.Unix(1_800_000_000, 0)}
	dir := t.TempDir()
	ctx := context.Background()

	a := testBroker(t, f, dir, ck)
	beginCall(a, "c1")
	a.SyncParking(ctx)
	if len(a.ParkedStatus()) != 1 {
		t.Fatal("not parked")
	}
	// a is gone (SIGKILL: no ResumeOnShutdown). The call ended meanwhile.

	b := testBroker(t, f, dir, ck)
	b.LoadParked(ctx)
	if len(b.ParkedStatus()) != 1 {
		t.Fatalf("not re-adopted: %+v", b.ParkedStatus())
	}
	b.SyncParking(ctx)
	if f.gpu[pidJob] != 1258 || len(b.ParkedStatus()) != 0 {
		t.Fatalf("orphaned after restart: gpu=%v owned=%v", f.gpu, b.ParkedStatus())
	}
}

// Death inside the window where seethis has frozen the process but the broker
// had not yet written its record id: only the intent (pid, no id) is on disk.
func TestCrashMidParkAdoptsByPID(t *testing.T) {
	f := newFake(gpuSet())
	ck := &clock{time.Unix(1_800_000_000, 0)}
	dir := t.TempDir()
	ctx := context.Background()
	if _, err := f.Park(ctx, pidJob, "", false); err != nil {
		t.Fatal(err)
	}
	intent, _ := json.Marshal([]parkEntry{{PID: pidJob, Kind: "foreign", Mode: "ram", MiB: 1258}})
	os.WriteFile(dir+"/parked.json", intent, 0o644)

	b := testBroker(t, f, dir, ck)
	b.LoadParked(ctx)
	got := b.ParkedStatus()
	if len(got) != 1 || got[0].ID == "" {
		t.Fatalf("intent not adopted: %+v", got)
	}
	b.SyncParking(ctx)
	if f.gpu[pidJob] != 1258 {
		t.Fatal("adopted intent not resumed")
	}
}

func TestStartupDuringCallKeepsJobsFrozen(t *testing.T) {
	f := newFake(gpuSet())
	ck := &clock{time.Unix(1_800_000_000, 0)}
	dir := t.TempDir()
	ctx := context.Background()
	a := testBroker(t, f, dir, ck)
	beginCall(a, "c1")
	a.SyncParking(ctx)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"active_calls":1,"voice_legs":1,"inbound":{"inCall":false}}`))
	}))
	defer srv.Close()
	b := testBroker(t, f, dir, ck)
	b.Cfg.Call.HealthURL = srv.URL
	b.Startup(ctx)
	b.SyncParking(ctx)
	if _, ok := f.gpu[pidJob]; ok {
		t.Fatal("restart mid-call thawed the job")
	}
}

func TestDiskWhenRAMShortAndFallback(t *testing.T) {
	f := newFake(gpuSet())
	ck := &clock{time.Unix(1_800_000_000, 0)}
	b := testBroker(t, f, t.TempDir(), ck)
	b.env.headroom = func() int { return 1500 } // < 1258 + 1024 margin
	ctx := context.Background()
	beginCall(b, "c1")
	b.SyncParking(ctx)
	if got := b.ParkedStatus(); len(got) != 1 || got[0].Mode != "disk" {
		t.Fatalf("want disk, got %+v (calls %v)", got, f.calls)
	}
	b.CallEnd("c1")
	b.SyncParking(ctx)

	// criu refuses (e.g. an external pipe): RAM park if RAM can hold the bare VRAM.
	f.failDisk = true
	beginCall(b, "c2")
	b.SyncParking(ctx)
	if got := b.ParkedStatus(); len(got) != 1 || got[0].Mode != "ram" {
		t.Fatalf("want ram fallback, got %+v (calls %v)", got, f.calls)
	}
	b.CallEnd("c2")
	b.SyncParking(ctx)

	// Neither fits: leave it running, retry no sooner than a minute.
	b.env.headroom = func() int { return 800 }
	beginCall(b, "c3")
	b.SyncParking(ctx)
	n := len(f.calls)
	b.SyncParking(ctx)
	if len(b.ParkedStatus()) != 0 || len(f.calls) != n {
		t.Fatalf("expected one failed attempt and no retry storm: %v", f.calls)
	}
}

func TestLostWhileFrozenIsDropped(t *testing.T) {
	f := newFake(gpuSet())
	ck := &clock{time.Unix(1_800_000_000, 0)}
	b := testBroker(t, f, t.TempDir(), ck)
	ctx := context.Background()
	beginCall(b, "c1")
	b.SyncParking(ctx)
	f.dead[pidJob] = true
	b.CallEnd("c1")
	b.SyncParking(ctx)
	if len(b.ParkedStatus()) != 0 {
		t.Fatal("a dead frozen process is retried forever")
	}
}

func TestUnitFromCgroup(t *testing.T) {
	cases := map[string]string{
		"0::/user.slice/user-1000.slice/user@1000.service/app.slice/hotline-calld.service": "hotline-calld.service",
		"0::/system.slice/ollama.service":                                                  "ollama.service",
		"0::/user.slice/user-1000.slice/user@1000.service/app.slice/tmux-spawn-ee.scope":   "tmux-spawn-ee.scope",
		"0::/user.slice/user-1000.slice/user@1000.service/init.scope":                      "init.scope",
		"0::/user.slice/user-1000.slice/session-3.scope":                                   "session-3.scope",
	}
	for in, want := range cases {
		if got := unitFromCgroup(in); got != want {
			t.Errorf("%s: got %q want %q", in, got, want)
		}
	}
}

func TestResumeWakesHeldRequests(t *testing.T) {
	f := newFake(gpuSet())
	ck := &clock{time.Unix(1_800_000_000, 0)}
	b := testBroker(t, f, t.TempDir(), ck)
	ctx := context.Background()
	beginCall(b, "c1")
	b.SyncParking(ctx)
	b.mu.Lock()
	b.leases = map[string]time.Time{} // ended, without CallEnd's own wake
	wake := b.callWake
	b.mu.Unlock()
	b.SyncParking(ctx)
	select {
	case <-wake:
	default:
		t.Fatal("thaw did not wake requests held on a frozen llama-server")
	}
}
