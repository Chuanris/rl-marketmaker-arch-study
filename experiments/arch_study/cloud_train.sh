#!/usr/bin/env bash
# Train on a rented or free cloud machine: one process per CPU core, stops in time, continues later from the last checkpoint.
# Usage: MINUTES=660 bash cloud_train.sh [run_long.sh]
#   FROM=folder   results of an earlier session to continue from      SAVE=folder   copy the results there at the end
cd "$(dirname "$0")"; SCRIPT=${1:-run_long.sh}; export PY=${PY:-python3} JOBS=${JOBS:-$(nproc)}; MINUTES=${MINUTES:-10}
"$PY" -c 'import numpy, scipy' || { echo 'numpy and scipy are needed: pip install numpy scipy'; exit 1; }
mkdir -p out
if [ -n "$FROM" ]; then find "$FROM" -type f \( -name '*_mix_*.npz' -o -name '*_mix_*.log' \) ! -name '*_tmp.npz' -exec cp -n {} out/ \; ; echo "earlier results: $(ls out/*.npz 2>/dev/null | wc -l) files"; fi
echo "$SCRIPT with $JOBS processes for at most $MINUTES minutes, started $(date +%H:%M)"
timeout "${MINUTES}m" bash "$SCRIPT"; code=$?
rm -f out/*_tmp.npz
for f in out/*.log; do echo "$(basename "$f" .log): $(tail -n 1 "$f" | cut -c1-110)"; done
[ $code = 124 ] && echo 'TIME IS UP: not finished. Run again to continue from the last checkpoint.' || echo 'ALL JOBS ENDED'
if [ -n "$SAVE" ]; then mkdir -p "$SAVE"; cp out/* "$SAVE"/; echo "results copied to $SAVE"; fi
