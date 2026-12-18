#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${PYTHON:-python}"
sha256sum -c run.sha256
sha256sum -c control.sha256
sha256sum -c parallel.sha256
test "$(find jobs -name 's*t*f*.json' | wc -l)" = 180
sha256sum aggregate.py replay.py verify.py score.sh > scores.sha256
"$py" -u aggregate.py
"$py" -u verify.py
sha256sum results/* > results.sha256
echo 'Scoring complete'
