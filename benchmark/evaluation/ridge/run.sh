#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${BENCHMARK:?Set BENCHMARK}"
: "${RUNTIME:?Set RUNTIME}"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
sha256sum -c PLAN.sha256
python fit.py lock
echo prott5 prott5_inner esm2_8m esm2_35m esm2_150m esm2_650m aac_length dipeptide_aac_length pfam_presence | xargs -n 1 -P 9 python -u fit.py
python score.py
