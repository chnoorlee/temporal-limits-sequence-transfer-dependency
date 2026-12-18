#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py="${PYTHON:-python}"
sha256sum -c run.sha256
sha256sum shard.py parallel.sh > parallel.sha256
pids=()
fit () {
  local gpu=$1 model=$2 objective=$3
  for ss in 42 43 44; do
    for ts in 42 43 44; do
      PAIR="$ss-$ts" CUDA_VISIBLE_DEVICES="$gpu" "$py" -u shard.py "$model" "$objective" >"pair_${model}_${objective}_$ss-$ts.log" 2>&1 &
      pids+=("$!")
    done
  done
}
fit "$1" prot joint
fit "$2" esm joint
fit "$3" prot pure
fit "$4" esm pure
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
echo "failure flag $fail"
exit "$fail"
