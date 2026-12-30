# gpu-share

A small HTTP broker that sits on ollama's port and decides who gets the one 8 GB
GPU. It makes cvoiced (the TTS daemon) give its VRAM back before an LLM loads,
keeps the card free for live phone calls, serves selected models through the
turbo3 llama.cpp fork so they get a 262k context, and, since 2026-12-21, admits
every other GPU job through a lease (`gpu-share run`, `gpu_share.py`). A CUDA
process that took no lease still shows up, as an "unleased" tenant it can park.

## Why it exists

On 2026-11-02 piccolo-gorgone was generating at 10–14 tok/s instead of 41–44.
cvoiced held 2.4 GB, so ollama loaded the model 18/33 layers on GPU and the rest
on the CPU. Ollama evicts its *own* models when it needs room, but it cannot
evict another process. Nothing else on the box could either. Measured on the
RTX 4060, same prompts, temperature 0:

| Setup | Layers on GPU | Decode, short prompt | Decode, 15k-token prompt | Prefill |
|---|---:|---:|---:|---:|
| ollama q8_0 @64k, cvoiced resident | 18/33 | 14.3 tok/s | 10.5 tok/s | 1071 tok/s |
| ollama q8_0 @64k, GPU alone | 33/33 | 43.9 tok/s | 41.3 tok/s | 1885 tok/s |

piccolo at 64k alone uses 6.45 GB, which leaves no room for cvoiced. They cannot
coexist at any useful context, so the fix has to be cvoiced yielding the card.

## How it works

```
clients (OpenHands, agents, hotline-calld)
        │  :11434
        ▼
   gpu-share ──── /v1/* for routed models ──► turbo3 llama-server (child, :11436)
        │    └─── everything else ───────────► ollama (:11435)
        │
        ├─ before any load: snapshot VRAM (nvidia-smi, ollama /api/ps, cvoiced's PID)
        │  and evict what has to go: cvoiced first, then idle LLMs, largest first
        ├─ call lease (hotline-calld): reserve 5.1 GB from ring to hang-up,
        │  and freeze every other GPU job with seethis until hang-up
        └─ reconcile every 5 s: health-poll calls, stop an idle llama-server,
           evict an ollama model left split across CPU and GPU once it fits fully
```

- **cvoiced yields by exiting.** It is sent `POST /yield` and exits after its
  in-flight synthesis; systemd restarts it empty, holding 0 MiB. Older
  cvoiced builds without `/yield` get `systemctl --user restart` instead.
  `/unload` is deliberately not used: it leaks ~780 MB per cycle (cvoice's own
  measurement), so only a process exit gives all the memory back. cvoiced
  reloads lazily on its next request, and hotline-calld already warms it at ring time.
- **Why it sits in the request path rather than watching.** Ollama picks the
  layer split at load time, from the VRAM free at that moment. A watcher on
  `/api/ps` would only see the split after it was decided, and the model stays
  split until it unloads. So the yield must happen *before* the load, which
  means the request has to pass through something.
- **Calls outrank LLMs.** Between `call/begin` and `call/end` the call's budget
  is off limits: Whisper large-v3 ~1.9 GB, cvoiced ~2.4 GB, bge-m3 0.66 GB.
  An LLM load that cannot fit beside it is held, not split. After `hold_s`
  (120 s) it gets `503` and `Retry-After: 30`. A call evicts even an in-flight
  LLM (`call.evict_inflight`), because the call is interactive and an LLM client can retry.
  An LLM load never interrupts another LLM's request.
- **Routing.** `models` maps a client-visible name to a `profile` (GGUF, ctx,
  K/V cache types). `/v1/chat/completions` and `/v1/completions` for a routed
  name go to llama-server. One profile runs at a time; switching restarts it
  (2–5 s once the weights are in page cache). The GGUF is resolved through
  ollama's manifest, never by a remembered blob hash. Sampling defaults come
  from the model's ollama params (temperature 1, top_k 20, top_p 0.95,
  presence_penalty 1.5 for piccolo), so a client sending none samples as before.
  `/api/show` reports the profile's context in `num_ctx`, and `/api/tags`,
  `/v1/models` and `/api/ps` list the alias names.
- **Degrades instead of failing.** No nvidia-smi or a failed snapshot: requests
  are forwarded unmanaged. llama-server missing or crashing on load: the routed
  model is served by stock ollama.

### Calls freeze other GPU jobs (seethis)

Before 2026-12-20 the broker could only evict what it understood: cvoiced, ollama
models and its own llama-server. A torch job or any other CUDA process kept its
VRAM, and its compute, through a call. Now, for as long as a call is up, every
other GPU user is frozen with [seethis](../seethis) (manager-27's tool) and thawed
after hang-up.

- **What is a call.** A lease (`call/begin` to `call/end`, renewed every 30 s), or
  calld's `/health` saying `voice_legs > 0` or `inbound.inCall`. **Not
  `active_calls`**: it counts conversations not yet closed, and an answered
  outbound call can leave its conversation open after the BYE, so it can read 1
  with nobody on the phone (hotline-call HANDOFF.md, 2026-12-20). Keyed on it,
  parking would have frozen his jobs indefinitely. The health poll ignores it
  now for the old eviction hold as well.
- **What gets frozen.** Every CUDA process in `nvidia-smi` that is this uid's,
  holds at least `min_mib` (256), and is not in `never_units` (cvoiced,
  hotline-calld with its Whisper, ollama, the broker) or `never_exe` (browsers,
  the compositor). A browser's GPU process does show up as a CUDA app: Chrome's
  held 105 MiB during testing, and freezing it would hang someone's browser for
  nothing. Ollama models are not frozen: seethis cannot park the ollama runner,
  so they keep the unload path. The broker's own llama-server is frozen when it
  is mid-request, so the stream pauses instead of dying; idle, it is just stopped.
  A job started mid-call is frozen within one reconcile tick (5 s).
- **RAM or disk.** He asked for "hibernated to disk". Measured on this box, same
  job, both modes free the VRAM within 2 s of `call begin`, but disk is 3-5x
  slower out and back, and the way back sits right after hang-up:

  | Job (VRAM) | RAM park: out / back | Disk hibernate: out / back |
  |---|---:|---:|
  | torch, 1.4 GB | 0.61 s / 0.40 s | 1.84 s / 1.77 s |
  | torch, 4.1 GB | 1.74 s / 0.87 s | 9.10 s / 4.88 s |
  | llama-server mid-stream, 3.4 GB | 5.16 s / 0.97 s | not allowed (below) |

  So `park.mode: auto` parks in RAM, and hibernates to disk only when
  `MemAvailable + SwapFree` cannot hold the job's VRAM plus `ram_margin_mib`
  (1 GiB). If CRIU refuses a dump (an external pipe, say), it falls back to RAM
  when RAM can hold the bare VRAM; if neither fits, the job keeps running and the
  failure is logged. `mode: ram` or `mode: disk` forces one. The llama-server
  child is never dumped to disk: its exit would look like a crash to the broker.
- **A call may park with less than the margin.** When the parent waits (no
  disk) and RAM holds the bare VRAM but not `ram_margin_mib`, a call still parks
  it, logs `!!! RAM MARGIN SHORT`, and keeps the warning on the entry in
  `gpu-share status`, so a later OOM kill has an explanation on record.
- **Disk only for a process nobody waits on** (since 2026-12-21). A CRIU dump
  ends the original process even when it succeeds, so a parent waiting on it (a
  shell, a `gpu-share run` wrapper, a worker pool) sees its child die. Disk is
  used only when the parent is PID 1 or a systemd manager; otherwise RAM, if RAM
  holds the bare VRAM, or the job keeps running and the skip is logged. A unit's
  main process, which systemd does wait on, goes through `seethis --unit`: a
  runtime `Restart=no` drop-in for the dump, restore through the unit's own
  ExecStart, so no second copy starts and systemd tracks the restored one.
- **Correctness, measured.** A deterministic torch job writes a checksum chain
  every 0.2 s; `bench/park/verify.py` recomputes it on the CPU. Every run
  (RAM and disk, 1.4 and 4.1 GB, a broker kill -9 in between, the cap) came back
  step-contiguous with matching checksums. The llama-server frozen at token 100
  for 13 s produced text byte-identical to three warm runs without a call.
- **Cap.** One call episode may hold jobs frozen for `max_s` (3600 s). Past
  that, everything is resumed even though the call still looks up, a
  `!!! CAP` line is logged and noted in `gpu-share status`, and nothing more is
  frozen until the call state clears. A stuck call signal costs at most an hour.
- **Crash safety.** Ownership lives in `state_dir/parked.json`, written *before*
  seethis is asked to freeze (an intent with the PID), then updated with
  seethis's record id. A new broker re-adopts what `seethis status` still holds
  (by id, or by PID for a bare intent) and thaws it once no call is up. It reads
  calld's health once *before* that first pass, so a restart in the middle of a
  call does not thaw jobs. Tested live: kill -9 while frozen with calld still
  reporting a call, restart, job stays frozen, call ends, job resumes intact.
  A clean stop (SIGTERM: `systemctl stop`, `ownbox update`, `ownbox remove`)
  resumes everything first, so removing gpu-share cannot strand a frozen job.

### Every GPU job goes through a lease

Before 2026-12-21 the broker managed ollama, its llama-server and cvoiced, and
learned about anything else only when a call froze it. Now a job asks first:

```sh
gpu-share run --mib 1700 --class batch --name news-clips -- news-clips render …
```

```python
from gpu_share import gpu_lease          # client/python/gpu_share.py, vendored
with gpu_lease("news-clips", mib=1700, cls="batch") as lease:
    model = WhisperModel(..., device=lease.device)
```

- **Classes.** `call` 100 (call/begin) > `interactive` 70 (someone is waiting)
  > `llm` 50 (ollama and llama-server loads, implicit) > `batch` 20. A request
  may reclaim a job only of a **strictly lower** class; equal classes wait for
  each other and never preempt. Idle reloadable tenants (cvoiced, an idle ollama
  model, an idle llama-server) cost a few seconds' reload, so any admitted load
  may still evict them, as before.
- **Unleased.** Any CUDA process of this uid that no lease covers, at least
  `park.min_mib`, not in `never_units`/`never_exe`, is tenant `unleased`, ranked
  just under `lease.unleased_yields_to` (default `interactive`: only something a
  person is waiting on, or a call, may freeze his ad-hoc jobs; an ordinary LLM
  request may not). Nothing escapes `gpu-share status`.
- **How room is taken back**, per lease (`reclaim`): `park` (default; seethis,
  resumed later), `stop` (`stop_cmd` or SIGTERM: for servers that reload, like
  ComfyUI), `yield` (POST `yield_url`, the cvoiced pattern), `restart` (a
  stateless unit), `none` (never reclaimed; only calls can freeze it). Unleased
  jobs are parked. Nothing is killed for good.
- **Reloadable servers.** A lease with `reloadable` (reclaim stop, yield or
  restart) is a server that is cheap to bring back. While no request is in
  progress it yields to any admitted load, exactly like an idle ollama model;
  while marked busy (`POST lease/busy {"lease","busy":true}`, `gpu-share lease
  busy|idle ID`, `gpu_share.busy()`) only to a strictly higher class. Marks
  count, and lapse 15 min after the last one so a crashed client cannot pin the
  server. local-image runs ComfyUI this way: `gpu-share run --class interactive
  --reclaim stop --reloadable -- main.py ...`, busy only during a render, so a
  ComfyUI an agent forgot to stop no longer keeps LLMs off the card.
- **Parks for a lease are RAM-only** and need the job's VRAM plus
  `park.ram_margin_mib` free in RAM; otherwise the victim keeps running and the
  requester waits. Measured why: the first live run, with swap full, ended in a
  global OOM; the CUDA checkpoint failed after 40 s and the job was SIGKILLed. A
  lease can wait; the victim's lost work cannot be redone.
- **A lease is granted only when the room is really free** (`waitFree`), and a
  victim whose park failed is not planned on again for a minute.
- **Resume.** What a call froze is thawed when the call ends, as before. What a
  lease or LLM load froze is thawed when its VRAM fits again, highest class
  first, never while a lease is waiting, and not within `resume_grace_s` (20 s)
  of the last admission, which covers a load that has not allocated yet.
- **Lifetime.** A lease is bound to a pid and ends with it (checked every 5 s),
  so a client cannot forget to release it. Without a pid it must renew within
  `ttl_s` (90 s). VRAM is attributed through the process tree, so a worker
  subprocess counts against its parent's lease.
- **VRAM estimate.** The caller's `mib` is a first guess. The broker samples
  the tree every tick and keeps the peak per lease name in
  `state_dir/learned-leases.json`; once measured, the next lease reserves the
  peak + 10%, whatever the caller asked (an overestimate must not hold memory
  forever), capped at the card minus `margin_mib` (it ran, so it fits).
  Until a fresh lease's process has allocated (`load_grace_s`, 120 s), its
  reservation counts as used, so two back-to-back grants cannot share the same
  free memory.
- **Loopback only.** `/gpu-share/lease*` and `/gpu-share/call/*` answer 403 to
  anything but 127.0.0.1/::1. The broker listens on 0.0.0.0 so the LAN and the
  tailnet reach ollama through it, and a lease can carry a `stop_cmd` (run with
  `sh -c`), a unit to restart, a `yield_url` to POST to, or a pid to SIGTERM.
  Status, plan and the model proxy stay open. (hotline-80's review caught this
  before it shipped.)
- **Degrades.** Broker down or older than leases: the client proceeds unmanaged
  and says so once. No room within `wait_s`: `gpu-share run` exits 75, or with
  `--cpu-ok` runs the command with `CUDA_VISIBLE_DEVICES=` and
  `GPU_SHARE_DENIED=1`; the Python helper raises `GpuDenied`, or with
  `cpu_ok=True` returns `device="cpu"`. Inside a lease (`GPU_SHARE_LEASE` set)
  nested clients do not ask again.

Measured live 2026-12-21 (side-port broker, `bench/lease/run.sh`): a batch job
under `gpu-share run` (710 MiB) and a bare unleased job (610 MiB) on the card; an
interactive lease for 7000 MiB through `gpu_share.py` was granted in 2.83 s after
parking both, the batch one first (lowest class), in RAM (1.46 s and 0.53 s out).
After the interactive job exited, both resumed 4.3 s later (0.41 s and 0.37 s
back); the batch job's checksum chain over 900 steps came back contiguous and
matching. The interactive job's measured peak was 6108 MiB.

### The turbo3 fork, measured

`~/data/llama-turbo3` is [Madreag/turbo3-cuda](https://github.com/Madreag/turbo3-cuda)
(from TheTom/llama-cpp-turboquant), forked to BogdanStamenovic/turbo3-cuda with a
CUDA 13 build fix. piccolo-gorgone (qwen35, 262144 native, only 8 of 32 layers
carry KV):

| KV (K/V) | Largest ctx that fits 8 GB | VRAM at that ctx | Decode @0 / @16k | KLD vs f16 KV | Top-1 agree |
|---|---:|---:|---:|---:|---:|
| f16 | <128k | — | 44.2 / 40.9 | 0 (reference) | 100% |
| q8_0 | 128k | 7656 MiB | 43.9 / 41.1 | 0.0025 | 95% |
| q4_0 | 192k | 7332 MiB | — | 0.0090 | 85% |
| q8_0 / turbo3 | <262k | — | — | 0.0171 | 85% |
| turbo4 | <262k | — | — | 0.0213 | 85% |
| **turbo3** | **262k** | **7384 MiB (7746 peak)** | **43.8 / 39.1** | **0.0246** | **80%** |

At a real 89,845-token prompt through the broker, turbo3 prefilled at 1444 tok/s
and decoded at 30.3 tok/s, and answered correctly.

**Read the KLD column honestly.** turbo3 buys 4× today's context at ≤5% speed,
but its error is ~10× q8_0's, and worse than plain q4_0's. The KLD is the fork's
own `quality-tests/kl_divergence.py`: top-10 logprobs, next token, 60 wikitext-2
prompts of ~2k tokens. An f16-vs-f16 rerun gives exactly 0, so the gaps are not
run-to-run noise. It is still a screen, not a verdict: small n, a short context,
a top-k approximation. Hence two profiles:

| Name clients send | Profile | Use it for |
|---|---|---|
| `piccolo-gorgone:9b` | turbo3 @262144 | the long context he asked for |
| `piccolo-gorgone:9b-q8` | q8_0 @131072 | 2× the old 64k, near-lossless |

Which one is the default name is his call. It is one line in `config.json`.

### Models that are not in ollama

A profile may name a `gguf` instead of an `ollama_model`, and bring its own
`llama_server` build, `env` and `port`, for an architecture the turbo3 fork cannot
load. The port must differ from `turbo_port`: on the shared one, piccolo could not
start right after Qwen stopped ("couldn't bind HTTP server socket").
`fit: true` leaves layer placement and KV types to that build.

| Name clients send | Profile | Measured 2026-12-30 |
|---|---|---|
| `qwen4:35b` | Qwen4-35B-A3B UD-IQ2_XXS @32768, llama.cpp b13806 `--moe-cache-fit` | about 6.9 GB VRAM, 48-64 tok/s |

It appears in `/api/tags` and `/v1/models` like any other name. `/v1/chat/completions`
is passed through; ollama-native `/api/chat` and `/api/generate` are translated to it
(`internal/broker/native.go`): streaming, thinking, tool calls, `options`, `format`,
load and unload. There is no stock-ollama fallback: if its llama-server cannot start,
the request gets a 503. No images and no embeddings. `options.num_ctx` is ignored, as
the context is fixed by the profile.

## Install

```sh
ownbox install gpu-share        # builds (needs go), installs the user unit, starts it
gpu-share-frontdoor on          # moves ollama to :11435 (sudo) and the broker onto :11434
```

Setup asks before the front-door step. Without a TTY it skips it, and the broker
runs on a side port (127.0.0.1:11437) in front of the untouched ollama. Update
rebuilds, keeps `~/.config/gpu-share/config.json`, and restarts the unit. Remove
puts ollama back on :11434 first, so ollama is never stranded, and asks before
deleting config and logs.

## Usage

```sh
gpu-share status                    # tenants, VRAM, leases, frozen jobs ("parked"), recent evictions
gpu-share plan piccolo-gorgone:9b   # dry run: what that load would evict
gpu-share args piccolo-gorgone:9b   # the llama-server command line it would run
gpu-share call begin|renew|end      # the call lease, by hand
gpu-share run --mib N [--class C] -- CMD   # run CMD under a job lease (exit 75: no room)
gpu-share lease acquire|renew|release      # a job lease, by hand (daemons)
gpu-share config                    # effective config (file overrides built-in defaults)
gpu-share-frontdoor status|on|off [--dry-run]
```

Call lease contract (used by hotline-calld):

| Request | Response |
|---|---|
| `POST /gpu-share/call/begin {"id":"…"}` | `{"lease","ttl_s":90,"evicting",plan}`, at once (~50 ms); evictions run in the background |
| `POST /gpu-share/call/begin {"id":"…","wait_s":N}` | the same, but returns once parking and evictions are done (`"ready":true`) or after N s |
| `POST /gpu-share/call/renew {"lease"}` | `{"ok":true}`, or 404 if expired (begin again) |
| `POST /gpu-share/call/end {"lease"}` | `{"ok":true}`; held loads proceed |

Renew every 30 s. As a backstop, the broker polls `127.0.0.1:8792/health`
(`voice_legs`, `inbound.inCall`; not `active_calls`, see above), so a call
without a lease is still protected and a crashed calld's lease expires after 90 s.

Job lease contract (everything that is not a call, ollama or the llama-server):

| Request | Response |
|---|---|
| `POST /gpu-share/lease {"name","mib","class","pid","reclaim","yield_url","stop_cmd","unit","wait_s"}` | 200 `{"lease","need_mib",plan}` once there is room; 503 `{"reason","retry_after":30}` after `wait_s` (default 120, max 3600); 400 on a bad request |
| `POST /gpu-share/lease/renew {"lease"}` | only for a lease without a pid |
| `POST /gpu-share/lease/release {"lease"}` | `{"ok"}`; a pid-bound lease is also released when the pid exits |
| `POST /gpu-share/lease/busy {"lease","busy"}` | marks a reloadable lease's server busy (true) or done with a request (false) |

`lease` config: `default_wait_s` 120, `max_wait_s` 3600, `ttl_s` 90,
`load_grace_s` 120, `resume_grace_s` 20, `unleased_yields_to` interactive.

Parking config (`park` in config.json, defaults shown by `gpu-share config`):

| Field | Default | Meaning |
|---|---|---|
| `enabled` | true | off: calls only evict, as before |
| `seethis` | ~/.local/bin/seethis | missing binary: parking off, logged once |
| `mode` | auto | auto, ram or disk |
| `ram_margin_mib` | 1024 | RAM kept free beyond the frozen VRAM before choosing disk |
| `max_s` | 3600 | cap per call episode |
| `timeout_s` | 10 | how long a park waits for in-flight CUDA work |
| `min_mib` | 256 | smaller GPU users are left running |
| `never_units` | cvoiced, hotline-calld, ollama, gpu-share, hotlined, hotline-ios, hotline-sipprobe | never frozen |
| `never_exe` | chrome, chromium, firefox, gnome-shell, Xwayland, Xorg | never frozen |
| `turbo` | true | freeze a busy llama-server instead of killing its request |

## Limitations

What works today has been exercised on the 4060 (2026-11-02, side port): yield,
cold start, tool calls, a 90k prompt, call hold and release, profile switch,
eviction for an ollama load, split repair, idle stop. What does not exist yet, or is weak:

- **Ollama-native `/api/chat` and `/api/generate` for a routed model with an
  `ollama_model` go to stock ollama** (64k, q8_0), after the llama-server is stopped. llama-server does not
  speak that protocol, and a translator is not built. OpenHands uses `/v1`, so it
  gets turbo3. A local agent on `/api/chat` does not.
- **Reasoning field name differs.** Ollama's `/v1` returns `message.reasoning`;
  llama-server returns `reasoning_content`. litellm reads the latter. A client
  that hard-codes `reasoning` would see nothing.
- **cvoiced outside calls is not leased.** Batch users (kiri-wake, standin)
  reload cvoiced on their own. If an LLM holds 7.7 GB at that moment, cvoiced's
  load falls back to CPU (slow, still works). Only calls are protected.
- **Cold-start cost of yielding.** cvoiced: 0.8 s process + 8.0 s model load;
  a fully cold `/speak` is 6.0 s, warm 0.4 s. hotline-calld warms it at ring
  time, so a call answered after ~9 s of ringing hears no delay. An inbound call
  auto-answered at 1.5 s may hear several seconds of silence before the first word.
- **One llama-server, one profile at a time.** Two requests for different
  profiles serialize behind a 2–5 s restart.
- **VRAM need for an ollama model never seen loaded** is estimated as weights ×
  1.15 + 512 MiB. Once seen fully loaded, the real size is learned (in memory only).
- **Killing the broker** stops the llama-server child (Pdeathsig, and
  KillMode=control-group), and so drops any in-flight turbo request. That
  includes `ownbox update`, which restarts the unit.
- The q4_0-K + turbo3-V combination deadlocks in prefill on this build, and
  q8_0-K + q4_0-V runs on a slow path. Neither is offered as a profile.
- turbo3 at 262k leaves ~440 MiB spare at peak. Larger batches or `-np > 1`
  will not fit.

Parking (2026-12-20):

- **Not exercised with a real phone call.** Calls were simulated with
  `gpu-share call begin/end` and a stand-in for calld's `/health`, against a
  second broker on a side port. The live broker runs the same code since then.
- **"Parked by a call" vs "hung".** A job (an agent's FLUX render, a training run)
  stalls for the whole call, up to the 1 h cap. To tell the two apart:
  `seethis status` lists it with state `parked`/`hibernated`, and
  `gpu-share status` shows it under `"parked"` with `call_active: true`. If
  neither lists it, it is not frozen by a call.
- **Every eligible job is frozen on every call**, even one that would fit beside
  the call's 5.1 GB reserve. That follows his words ("calls get priority");
  freezing only what the call plan needs gone would be a small option, not built.
- **A frozen job is frozen, not slower.** Anything talking to it (a training
  loop's dataloader workers, a client of a frozen server) waits too, and may hit
  its own timeouts on a long call. A client of the frozen llama-server sees its
  stream stall for the whole call.
- **RAM park holds the VRAM contents in host RAM** for the length of the call.
  The headroom check runs per job, at freeze time; RAM that fills up later in
  the call is not re-checked.
- **Disk hibernate is CRIU** (`sudo -n criu`): a process with an external pipe,
  socket or other resource CRIU cannot dump falls back to RAM, or stays running.
  Restore needs the original PIDs free. Images go to /mnt/offload; 1.4 GB of VRAM
  made a 2.2 GB image.
- **The cap is per call episode, not per job.** A job frozen late in a long call
  is thawed at the same moment as one frozen at the start.
- **Another user's GPU processes are never frozen** (seethis would need root for
  them), nor anything below 256 MiB.
- **seethis is a separate ownbox tool.** gpu-share does not install it; without
  it, calls only evict, as before.

Leases (2026-12-21):

- **A lease on a long-lived pid must be released on every exit path.** A
  daemon that leases around a model load (hotlined's voice) is never reaped by
  exit; an exception between acquire and use leaks the reservation until the
  daemon restarts (hotline-80 fixed one such path in hotline f0831cc).
- **Lease state is in memory.** A broker restart forgets granted leases; their
  processes then show as `unleased` until they exit (the learned peaks persist).
  What the broker parked is re-adopted from `parked.json` as before.
- **A job parked by a lease has no cap.** It waits until its VRAM fits again. If
  the higher-class holder never leaves (a ComfyUI left resident), the job stays
  frozen; `gpu-share status` shows it under `parked` with `for`.
- **Cooperative, not enforced.** Nothing stops a process from using CUDA without
  asking. The catch-all makes it visible and reclaimable, not prevented.
- **Attribution is by process tree** (32 levels). A job that hands work to a
  daemon outside its tree (cvoiced via HTTP, say) does not carry that VRAM.
- **Busy LLMs are never reclaimed by a lease**, even an interactive one: only a
  call stops an in-flight LLM request. An interactive lease waits for it.
- **Live-tested only on a side-port broker** with torch stand-ins, at small
  sizes: the box had swap 93% full, and after two global OOMs the harness now
  refuses to run unless MemAvailable >= jobs + 2 GiB and SwapFree >= 1 GiB.

## Next steps

He asked for the same priority for **RAM and CPU time** later ("calls get
priority so other stuff gets hibernated"). Not built. The likely shape: during a
call, lower other jobs' CPU weight (`systemd-run`/cgroup `cpu.weight`, or
SIGSTOP for the worst offenders) and, when MemAvailable drops below what the call
needs, hibernate the largest non-call processes to disk with seethis. The call
detection, the ownership file and the cap built here would carry over.
