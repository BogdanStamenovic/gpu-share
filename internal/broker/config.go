package broker

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// Profile is one way of serving a model through the turbo3 llama-server.
// Switching profiles means restarting llama-server, because KV type and
// context size are fixed at load time.
type Profile struct {
	// Ollama model whose GGUF blob is served, resolved through ollama's
	// manifest (never a remembered hash: two models here share a family and
	// an earlier session measured the wrong blob).
	OllamaModel string   `json:"ollama_model"`
	GGUF        string   `json:"gguf,omitempty"` // explicit path; overrides OllamaModel
	Ctx         int      `json:"ctx"`
	CacheK      string   `json:"cache_k"`
	CacheV      string   `json:"cache_v"`
	MiB         int      `json:"mib"` // measured VRAM footprint once loaded
	ExtraArgs   []string `json:"extra_args,omitempty"`
	// Another llama-server build for this profile, with its environment (e.g.
	// LD_LIBRARY_PATH): an architecture the turbo3 fork does not know yet.
	LlamaServer string            `json:"llama_server,omitempty"`
	Env         map[string]string `json:"env,omitempty"`
	// Port for that build. It must differ from turbo_port: the turbo3 fork cannot
	// bind a port another build closed moments ago (seen 2026-12-30, on a switch).
	Port int `json:"port,omitempty"`
	// Fit leaves layer placement and KV types to that build (extra_args, e.g.
	// --moe-cache-fit): no -ngl, -fa, -ctk or -ctv from the broker.
	Fit bool `json:"fit,omitempty"`
}

// ggufOnly: no ollama model behind the profile, so stock ollama can neither
// answer its native endpoints nor be the fallback.
func (p Profile) ggufOnly() bool { return p.OllamaModel == "" }

type Config struct {
	Listen     string `json:"listen"`
	Ollama     string `json:"ollama"`
	MarginMiB  int    `json:"margin_mib"`
	StateDir   string `json:"state_dir"`
	LoadWaitS  int    `json:"load_wait_s"`
	HoldS      int    `json:"hold_s"` // how long an LLM load waits for a call to end before 503
	ReconcileS int    `json:"reconcile_s"`

	LlamaServer string `json:"llama_server"`
	TurboPort   int    `json:"turbo_port"`
	KeepAliveS  int    `json:"keep_alive_s"`

	// Ollama models directory, for manifest/blob resolution.
	OllamaModels string `json:"ollama_models"`

	// Model name as clients send it -> profile name. Names not listed go to ollama.
	Models   map[string]string  `json:"models"`
	Profiles map[string]Profile `json:"profiles"`

	Cvoice Cvoice   `json:"cvoice"`
	Call   Call     `json:"call"`
	Park   Park     `json:"park"`
	Lease  LeaseCfg `json:"lease"`
}

// LeaseCfg: jobs other than ollama/turbo/cvoiced ask for room through
// POST /gpu-share/lease; see lease.go.
type LeaseCfg struct {
	DefaultWaitS int `json:"default_wait_s"`
	MaxWaitS     int `json:"max_wait_s"`
	TTLS         int `json:"ttl_s"` // leases without a pid must renew within this
	// LoadGraceS: a fresh lease's not-yet-allocated VRAM counts as used this long.
	LoadGraceS int `json:"load_grace_s"`
	// ResumeGraceS: nothing parked by a lease is thawed this soon after a grant.
	ResumeGraceS int `json:"resume_grace_s"`
	// UnleasedYieldsTo: the lowest class that may freeze a CUDA process nobody
	// leased. "interactive" (default): only something a person is waiting on,
	// and calls; an ordinary LLM request may not freeze his ad-hoc jobs.
	UnleasedYieldsTo string `json:"unleased_yields_to"`
}

// Park: during a call, freeze every other GPU user with seethis and thaw it
// after hang-up.
type Park struct {
	Enabled bool   `json:"enabled"`
	Seethis string `json:"seethis"` // seethis binary; parking is off if it is missing
	// Mode: "auto" parks in RAM when MemAvailable+SwapFree holds the process's
	// VRAM plus RAMMarginMiB, otherwise hibernates to disk. "ram" or "disk" force one.
	Mode         string `json:"mode"`
	RAMMarginMiB int    `json:"ram_margin_mib"`
	// MaxS caps one call episode: past it everything is resumed even though
	// the call still looks active, and nothing more is parked until it clears.
	// A stuck call signal must not freeze his jobs indefinitely.
	MaxS     int `json:"max_s"`
	TimeoutS int `json:"timeout_s"` // seethis park --timeout (CUDA lock wait for in-flight work)
	// NeverUnits: processes in these systemd units are never frozen: the
	// call's own GPU users, ollama (seethis cannot park its runner), and the broker.
	NeverUnits []string `json:"never_units"`
	// NeverExe: executables (argv[0] basename) never frozen. A browser's GPU
	// process shows up as a CUDA app (Chrome's, 105 MiB, on 2026-12-20);
	// freezing it hangs someone's browser to win back almost nothing.
	NeverExe []string `json:"never_exe"`
	// MinMiB: smaller GPU users are left running; not worth freezing.
	MinMiB int `json:"min_mib"`
	// Turbo: park the broker's own llama-server when it is mid-request,
	// instead of killing the request. An idle one is still stopped.
	Turbo bool `json:"turbo"`
}

type Cvoice struct {
	URL       string `json:"url"`
	TokenFile string `json:"token_file"` // cvoice's config.toml; [server] token
	Unit      string `json:"unit"`       // user unit, restarted as a fallback when /yield is absent
}

type Call struct {
	ReserveMiB int      `json:"reserve_mib"`
	LeaseTTLS  int      `json:"lease_ttl_s"`
	HealthURL  string   `json:"health_url"` // hotline-calld health: backstop for a missing begin/end
	Models     []string `json:"models"`     // ollama models the call itself uses; never evicted during a call
	// EvictInflight: during a call, stop an LLM even mid-generation. A call is
	// interactive and an LLM client can retry; set false to wait instead.
	EvictInflight bool `json:"evict_inflight"`
}

func Default() Config {
	home, _ := os.UserHomeDir()
	return Config{
		Listen:       "0.0.0.0:11434",
		Ollama:       "http://127.0.0.1:11435",
		MarginMiB:    300,
		StateDir:     filepath.Join(home, ".local/state/gpu-share"),
		LoadWaitS:    20,
		HoldS:        120,
		ReconcileS:   5,
		LlamaServer:  filepath.Join(home, "data/llama-turbo3/build/bin/llama-server"),
		TurboPort:    11436,
		KeepAliveS:   300,
		OllamaModels: "/mnt/windows/Users/Korisnik/.ollama/models",
		Models: map[string]string{
			"piccolo-gorgone:9b":    "piccolo-turbo3-262k",
			"piccolo-gorgone:9b-q8": "piccolo-q8-128k",
		},
		Profiles: map[string]Profile{
			// Measured 2026-11-02 on the RTX 4060: 7384 MiB after load, 7746 MiB peak with a
			// 90k-token prompt (compute buffers grow). KLD vs f16 KV 0.0246.
			//
			// -ub 256 since 2026-11-03. With the default ubatch this profile aborted six
			// times in 13 min under piccolo-bench (ggml_cuda_error <- pool_vmm alloc <-
			// launch_fattn: no VRAM left for the attention buffer), about 140 MiB of
			// headroom on a 7888 MiB card. bench/fit.py, same prompts, standalone:
			//   default ub  22.9k tok 7484 MiB 1871 t/s | 94.4k tok 7764 MiB 1422 t/s
			//   -ub 256     22.9k tok 7084 MiB 1824 t/s | 94.4k tok 7364 MiB 1377 t/s
			//   -c 196608   22.9k tok 6892 MiB 1850 t/s | 94.4k tok 7172 MiB 1413 t/s
			// -ub 256 buys 400 MiB for ~3% prompt speed and keeps the 262k context;
			// the smaller context is his call, not made here. Neither the single long
			// prompt nor a 60-turn cached conversation reproduced the abort standalone,
			// so this is margin, not a proven cure; llama-server logs now keep the
			// error text if it happens again.
			"piccolo-turbo3-262k": {OllamaModel: "piccolo-gorgone:9b", Ctx: 262144, CacheK: "turbo3", CacheV: "turbo3", MiB: 7400,
				ExtraArgs: []string{"-ub", "256"}},
			// 7656 MiB used, KLD 0.0025.
			"piccolo-q8-128k": {OllamaModel: "piccolo-gorgone:9b", Ctx: 131072, CacheK: "q8_0", CacheV: "q8_0", MiB: 7660},
		},
		Cvoice: Cvoice{
			URL:       "http://100.72.2.62:8760",
			TokenFile: filepath.Join(home, ".config/cvoice/config.toml"),
			Unit:      "cvoiced.service",
		},
		Call: Call{
			// Whisper large-v3 int8 ~1.9 GB + cvoiced ~2.4 GB + bge-m3 0.66 GB, per manager-6's measurements.
			ReserveMiB:    5100,
			LeaseTTLS:     90,
			HealthURL:     "http://127.0.0.1:8792/health",
			Models:        []string{"bge-m3:latest", "bge-m3"},
			EvictInflight: true,
		},
		Park: Park{
			Enabled:      true,
			Seethis:      filepath.Join(home, ".local/bin/seethis"),
			Mode:         "auto",
			RAMMarginMiB: 1024,
			MaxS:         3600,
			TimeoutS:     10,
			// hotlined is the Discord bridge and loads Whisper (~1.5 GB) while he is in a
			// voice channel; hotline-ios and hotline-sipprobe are on the call path. Freezing
			// any of them during a call would cut him off. Only hotlined uses the GPU today.
			NeverUnits: []string{"cvoiced.service", "hotline-calld.service", "ollama.service", "gpu-share.service",
				"hotlined.service", "hotline-ios.service", "hotline-sipprobe.service"},
			NeverExe: []string{"chrome", "chromium", "firefox", "gnome-shell", "Xwayland", "Xorg"},
			MinMiB:   256,
			Turbo:    true,
		},
		Lease: LeaseCfg{DefaultWaitS: 120, MaxWaitS: 3600, TTLS: 90, LoadGraceS: 120, ResumeGraceS: 20,
			UnleasedYieldsTo: "interactive"},
	}
}

// Load reads a JSON config over the defaults, so a config file only needs the
// fields it changes.
func Load(path string) (Config, error) {
	c := Default()
	if path == "" {
		return c, nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return c, nil
		}
		return c, err
	}
	if err := json.Unmarshal(b, &c); err != nil {
		return c, fmt.Errorf("%s: %w", path, err)
	}
	switch c.Park.Mode {
	case "auto", "ram", "disk":
	default:
		return c, fmt.Errorf("park.mode %q: want auto, ram or disk", c.Park.Mode)
	}
	if _, ok := Classes[c.Lease.UnleasedYieldsTo]; !ok {
		return c, fmt.Errorf("lease.unleased_yields_to %q: want call, interactive, llm or batch", c.Lease.UnleasedYieldsTo)
	}
	for name, p := range c.Profiles {
		if p.OllamaModel == "" && p.GGUF == "" {
			return c, fmt.Errorf("profile %q needs ollama_model or gguf", name)
		}
		if p.LlamaServer != "" && (p.Port == 0 || p.Port == c.TurboPort) {
			return c, fmt.Errorf("profile %q has its own llama_server and needs its own port", name)
		}
	}
	for name, prof := range c.Models {
		if _, ok := c.Profiles[prof]; !ok {
			return c, fmt.Errorf("model %q maps to unknown profile %q", name, prof)
		}
	}
	return c, nil
}

func (c Config) IsCallModel(name string) bool {
	for _, m := range c.Call.Models {
		if m == name || strings.TrimSuffix(name, ":latest") == m {
			return true
		}
	}
	return false
}
