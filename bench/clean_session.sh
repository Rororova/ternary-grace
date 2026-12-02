#!/usr/bin/env bash
# Run GPU benchmarks on an idle GPU. If another GPU job shares the machine and supports a pause file,
# set TG_PAUSE_CTL (json control file) and TG_PAUSE_LOG (its log, one ' step ' line per step) in
# bench/local.env: the job is paused at its next step boundary and resumed on exit.
# Usage: bench/clean_session.sh OUTDIR  (commands to run are in bench/session_cmds.sh)
set -u
OUT=$1; mkdir -p "$OUT"; : > "$OUT/session.log"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$ROOT/bench/local.env" ] && source "$ROOT/bench/local.env"
CTL=${TG_PAUSE_CTL:-}; LOG=${TG_PAUSE_LOG:-}
setstate() { python3 -c "import json,sys,time;open(sys.argv[1],'w').write(json.dumps({'state':sys.argv[2],'t':time.time()}))" "$CTL" "$1"; }
if [ -n "$CTL" ]; then
  trap 'setstate run' EXIT
  L=$(grep -c ' step ' "$LOG"); until [ "$(grep -c ' step ' "$LOG")" -gt "$L" ]; do sleep 2; done
  setstate pause
fi
for i in $(seq 1 60); do nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || break; sleep 3; done
sleep 3; nvidia-smi --query-gpu=utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv >> "$OUT/session.log"
cd "$ROOT" && source bench/session_cmds.sh "$OUT" >> "$OUT/session.log" 2>&1
