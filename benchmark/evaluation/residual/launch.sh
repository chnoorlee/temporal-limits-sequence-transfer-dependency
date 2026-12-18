#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py="${PYTHON:-python}"
sha256sum -c plan.sha256
sha256sum PLAN.md prepare.py provenance.json train.py > run.sha256
fit () {
  local gpu=$1 model=$2 objective=$3
  local file="train_${model}_${objective}"
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$py" -u train.py "$model" "$objective" >"$file.log" 2>&1 </dev/null &
  echo "$file $!"
}
fit "$1" prot joint
fit "$2" esm joint
fit "$3" prot pure
fit "$4" esm pure
wait
