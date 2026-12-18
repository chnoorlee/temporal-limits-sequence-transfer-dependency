#!/usr/bin/env bash
set -euo pipefail
py="${PYTHON:-python}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum analyze.py replay.py score.sh > scoring.sha256
for spec in pure seen B C; do
 until grep -q '^exit flag ' "$spec/launch.log" 2>/dev/null; do sleep 8; done
 grep -q '^exit flag 0' "$spec/launch.log"
 "$py" -u analyze.py "$spec" > "analysis_$spec.log" 2>&1 &
done
wait
for spec in A pure seen B C; do grep -q "^verified $spec" "analysis_$spec.log"; done
OPENBLAS_NUM_THREADS=3 "$py" -u replay.py
echo 'all estimates completed'
