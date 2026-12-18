#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py="${PYTHON:-python}"
sha256sum -c plan.sha256
sha256sum cross.py data.py inputs.json PLAN.md > frozen.sha256
mkdir -p logs jobs
[[ "$#" -gt 0 ]] || exit 1
cards=("$@")
total=$((9*$#))
pids=()
for ((i=0; i<total; i++)); do
    card=${cards[i%$#]}
    CUDA_VISIBLE_DEVICES="$card" "$py" -u cross.py "$i" "$total" >"logs/$i.log" 2>&1 &
    pids+=("$!")
    if (( (i+1)%$# == 0 )); then sleep 1; fi
done
fail=0
for pid in "${pids[@]}";do wait "$pid" || fail=1;done
echo "exit flag $fail"
exit "$fail"
