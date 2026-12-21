# HANDOFF (2026-11-02, gpu-share agent)

Report: https://claude.ai/artifact/M2dXnVNrndfKRULptyBgcL (private; source in report/index.html)

## State of the world (verify, don't trust: run these)
- `gpu-share status`, `gpu-share-frontdoor status`, `systemctl --user status gpu-share cvoiced`
- Live since 17:18: the broker (ownbox-installed, user unit gpu-share.service) owns *:11434.
  Ollama runs on 127.0.0.1:11435 via /etc/systemd/system/ollama.service.d/40-gpu-share.conf.
  Revert with `gpu-share-frontdoor off`.
- piccolo-gorgone:9b on /v1 = turbo3 @262144 (~/data/llama-turbo3/build/bin/llama-server,
  spawned on demand, stopped after 300 s idle). piccolo-gorgone:9b-q8 = q8_0 @131072.
  Which is the default name is Bogdan's open decision; the operator said keep turbo3.
- cvoice: shelved on ownbox (6ed3f18), POST /yield (a9b5f5d). The token-printing fix went to
  a subagent; see LOG for the result.
- hotline-calld: leases are wired (hotline-call c8d3720, switch `gpu_lease`) and verified
  live through :11434 by manager-6.
- Device map: archserver/gpu-share claimed and verified.

## 2026-12-20: parking (gpu-share-f8)
- During a call (lease, or calld /health voice_legs>0 || inbound.inCall; NOT active_calls)
  every other CUDA process is frozen with seethis and thawed after; see README "Calls
  freeze other GPU jobs". State: ~/.local/state/gpu-share/parked.json, `gpu-share status`
  ("parked"), `seethis status`. Cap 3600 s per call episode.
- Not yet exercised with a real phone call; asked Bogdan to call in.
- Not built: the RAM and CPU-time equivalents (README "Next steps").

## 2026-12-21: the whole GPU behind gpu-share (gpu-share-f8)
- Job leases: POST /gpu-share/lease (loopback only), `gpu-share run`, client/python/gpu_share.py
  (vendored as _gpu_share.py by consumers). Unleased CUDA processes are tenants too. README
  "Every GPU job goes through a lease". Learned peaks: ~/.local/state/gpu-share/learned-leases.json.
- Deployed: 00bcd42 (hotlined & call path in never_units), d925c98+29832f3 (leases, loopback
  guard, safe park modes). 40204ea (reloadable leases + lease/busy for local-image) was
  committed and waiting on hotline-80's review when this was written; check `git log origin/main`.
- Wired: news-sound 3024b9e, anchor-voice 8a883f4, news-clips, roomsight (all ownbox pushed),
  fgc-matchwatch f1e8305 (git only: the tool is not deployed, its venv is gone), hotline
  f98351c + hotline-80's f0831cc (hotlined restarted 04:08), local-image imagegen.py (edited in
  place; ~/.claude/skills/local-image is untracked, backup in the session scratchpad).
- hotline-call: findings and the lease contract sent to hotline-call-9a; their changes wait on Bogdan.
- Not measured: the real VRAM peaks of MusicGen/Chatterbox (first guesses 4500 MiB); they learn
  on the first morning brief. No live GPU runs of consumers: hotline-80's RAM rule
  (MemAvailable >= jobs + 2 GiB, SwapFree >= 1 GiB) was not met.
- Open for Bogdan: unleased_yields_to (default interactive; hotline-80 put it to him).

## Open / next
- Bogdan: default KV profile (turbo3 262k, KLD 0.0246, vs q8_0 128k, KLD 0.0025).
- Not built: an /api/chat and /api/generate translator for routed models (they go to stock ollama).
- Not on ownbox: ~/data/llama-turbo3 (the fork). It's a CUDA build of several GB, so shelving
  it means a build in ~/.local/share/ownbox/tools on a root disk with ~4.7 GB free. That
  needs a decision on where the build goes (/mnt/offload now has room). gpu-share's
  config points at its binary path.
- Not leased: batch cvoiced users outside calls (kiri-wake, standin).
- Not exercised live: a real phone call under the broker (only lease round-trips), and the
  fallback to ollama when llama-server is missing (code path only).
