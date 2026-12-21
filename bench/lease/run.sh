#!/bin/bash
# Live lease check against a test broker (default 127.0.0.1:11499, see bench/park for the
# fake calld /health). A batch job under `gpu-share run` and a bare (unleased) job share
# the card; then an interactive lease via the Python helper needs more than is free.
# Expected: the batch job is parked (lowest class), the unleased job keeps running
# (unleased ranks just under interactive... and above batch), the interactive job runs,
# and once it exits the batch job resumes; verify.py checks its checksum chain.
# GS_BIN, GS_URL, PY override.
set -u
H=$(cd "$(dirname "$0")" && pwd); J=$H/../park; OUT=${OUT:-/tmp/gs-lease-live}; mkdir -p "$OUT"
BIN=${GS_BIN:-gpu-share}; URL=${GS_URL:-http://127.0.0.1:11499}; P=${PY:-/mnt/offload/cvoice-venv/bin/python}
gs() { "$BIN" -url "$URL" "$@"; }
tenants() { gs status | python3 -c 'import json,sys;d=json.load(sys.stdin)
print("  parked:",[(p["pid"],p["mode"],p["mib"],p.get("for")) for p in d["parked"] or []])
[print("  ",t["kind"],t["name"][:34],t["mib"],"MiB prio",t["prio"],t.get("pids")) for t in d["tenants"] or []]'; }
# Box rule (hotline-80, 2026-12-21, after two global OOMs during these runs): run only if
# MemAvailable >= the jobs' VRAM + 2 GiB and SwapFree >= 1 GiB. Parking copies VRAM to RAM.
need=$(( ${BATCH_JOB:-600} + ${UNL_JOB:-500} + 2048 ))
read -r avail swapfree < <(awk '/MemAvailable/{a=$2} /SwapFree/{s=$2} END{print int(a/1024), int(s/1024)}' /proc/meminfo)
if [ "$avail" -lt "$need" ] || [ "$swapfree" -lt 1024 ]; then
  echo "SKIP: MemAvailable $avail MiB (need $need), SwapFree $swapfree MiB (need 1024)"; exit 3
fi
others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[ -n "$others" ] && { echo "ABORT: GPU not idle: $others"; exit 1; }
rm -f "$OUT"/b.out "$OUT"/u.out
setsid nohup "$BIN" -url "$URL" run --mib ${BATCH_MIB:-900} --name live-batch --class batch -- "$P" "$J/job.py" ${BATCH_JOB:-600} 900 "$OUT/b.out" </dev/null >"$OUT/b.log" 2>&1 &
setsid nohup "$P" "$J/job.py" ${UNL_JOB:-500} 900 "$OUT/u.out" </dev/null >"$OUT/u.log" 2>&1 &
for i in $(seq 120); do [ -s "$OUT/b.out" ] && [ -s "$OUT/u.out" ] && break; sleep 0.5; done
[ -s "$OUT/b.out" ] && [ -s "$OUT/u.out" ] || { echo "ABORT: jobs did not start"; cat "$OUT"/b.log "$OUT"/u.log; exit 1; }
sleep 6
echo "== before"; tenants
echo "== interactive lease (6000 MiB) via gpu_share.py"
"$P" "$H/interactive.py" "$H/../../client/python" "$URL" & IP=$!
sleep 5; tenants
a=$(wc -l <"$OUT/b.out"); u=$(wc -l <"$OUT/u.out"); sleep 4
echo "  in 4 s: batch steps $(( $(wc -l <"$OUT/b.out")-a )), unleased steps $(( $(wc -l <"$OUT/u.out")-u ))"
wait $IP; t0=$(date +%s.%N); b=$(wc -l <"$OUT/b.out")
for i in $(seq 600); do [ "$(wc -l <"$OUT/b.out")" -gt "$b" ] && break; sleep 0.1; done
echo "== batch resumed $(python3 -c "print(round($(date +%s.%N)-$t0,1))") s after the interactive job exited"; tenants
while ! grep -q DONE "$OUT/b.out"; do sleep 2; pgrep -f "job.py ${BATCH_JOB:-600} 900" >/dev/null || break; done
"$P" "$J/verify.py" "$OUT/b.out" ${BATCH_JOB:-600}
pkill -f "job.py ${UNL_JOB:-500} 900 $OUT/u.out"; sleep 3
gs status | python3 -c 'import json,sys;d=json.load(sys.stdin);print("  leases after:",[(l["name"],l["need_mib"],l["peak_mib"]) for l in d["leases"] or []])'
