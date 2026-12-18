#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python full.py lock
for model in aac_length dipeptide_aac_length esm2_650m esm2_8m_plus_dipeptide esm2_650m_plus_dipeptide
do
    for split in 0 1 2
    do
        echo "$model $split"
    done
done | xargs -n 2 -P 18 python -u full.py
OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6 "${LEGACY_PYTHON:-python}" -u legacy8.py
python full.py score
