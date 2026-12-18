#!/usr/bin/env bash
set -euo pipefail
export PYTHON="${PYTHON:-python}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
test "$#" -gt 0
sha256sum -c plan.sha256
for spec in pure seen B C; do
 mkdir -p "$spec"
 cp PLAN.md plan.sha256 data.py cross.py launch.sh "$spec/"
 (cd "$spec"; "$PYTHON" -u data.py >prepare.log 2>&1 && touch ready) &
done
for spec in pure seen B C; do
 for i in {1..240}; do [[ -e $spec/ready ]] && break; sleep 2; done
 test -e "$spec/ready"
 echo "start $spec"
 (cd "$spec"; bash launch.sh "$@" >launch.log 2>&1)
 echo "complete $spec"
done
