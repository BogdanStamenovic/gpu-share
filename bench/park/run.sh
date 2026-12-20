#!/bin/bash
# usage: run.sh NAME MIB STEPS HOLD_S
# Live park/resume check against a broker (default: a test broker on 127.0.0.1:11499 with
# a fake calld /health from health.py). Starts job.py, runs call begin/end around it,
# prints the timings, then verify.py checks the checksum chain. GS_BIN, GS_URL override.
set -u
S=$(dirname "$0"); BIN=${GS_BIN:-gpu-share}; N=$1; MIB=$2; STEPS=$3; HOLD=$4
GS="$BIN -url ${GS_URL:-http://127.0.0.1:11499}"
out=$S/$N.out; rm -f $out
setsid nohup /mnt/offload/cvoice-venv/bin/python $S/job.py $MIB $STEPS $out </dev/null >$S/$N.log 2>&1 &
JOB=$!
until [ -s $out ]; do sleep 0.2; kill -0 $JOB 2>/dev/null || { echo 'ABORT: job died'; tail -3 $S/$N.log; exit 1; }; done
sleep 3
others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -vw $JOB)
if [ -n "$others" ]; then echo "ABORT: other GPU users present: $others"; kill $JOB; exit 1; fi
echo "job $JOB, vram $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep -w $JOB)"
t0=$(date +%s.%N)
LEASE=$($GS call begin | python3 -c 'import json,sys;print(json.load(sys.stdin)["lease"])')
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -qw $JOB; do sleep 0.05; done
t1=$(date +%s.%N)
echo "begin -> VRAM freed: $(python3 -c "print(round($t1-$t0,2))") s; used now $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
a=$(wc -l <$out); sleep $HOLD; b=$(wc -l <$out)
echo "during the call: steps written in ${HOLD}s: $((b-a)); job alive: $(kill -0 $JOB 2>/dev/null && echo yes || echo 'no (pid gone, disk image)')"
$GS status | python3 -c 'import json,sys;d=json.load(sys.stdin);print("parked:",[(p["pid"],p["mode"],p["mib"]) for p in d["parked"] or []])'
t2=$(date +%s.%N); $GS call end $LEASE >/dev/null
until [ $(wc -l <$out) -gt $b ]; do sleep 0.05; done
t3=$(date +%s.%N)
echo "end -> next step written: $(python3 -c "print(round($t3-$t2,2))") s"
while ! grep -q DONE $out; do sleep 1; if ! pgrep -f "job.py $MIB $STEPS $out" >/dev/null; then break; fi; done
/mnt/offload/cvoice-venv/bin/python $S/verify.py $out $MIB
journalctl --user -u gs-live-broker --no-pager --since "-5min" | grep -E "park:|call:" | tail -6
