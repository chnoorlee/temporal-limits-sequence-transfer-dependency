# Crossed prediction and cell retrieval

Read PLAN.md first. The analysis uses previously inspected DepMap outcomes. All partitions share observations. Files under results are derived summaries. No cell profiles or per-cell predictions are distributed here.

## Recompute the interval tables

Use Python and NumPy in a scratch copy of this directory. Copy replay.py and results/component_sums.npz into the same layout in a clean directory. Run from there.

    OPENBLAS_NUM_THREADS=3 python replay.py

Compare results/metrics.csv and results/paired.csv with the archived tables. Both files matched byte for byte in a clean directory on the training server. Cross-platform numeric text formatting may vary. Each resample keeps predictions and cell panels fixed and reweights whole protein components. Contributions are stored by component. This check does not reconstruct training or individual predictions. Per-run and individual gene diagnostics require earlier stages.

## Refit only after acquiring the original inputs

Use a separate empty directory. Copy PLAN.md, plan.sha256, the .py files, run.sh, launch.sh and score.sh into it. Preserve LF bytes. Export absolute paths for PYTHON (compatible CUDA PyTorch and NumPy), DEPPROJ (the earlier benchmark/DepPLM-paper root containing code/, results/, data/ and supplemental_prott5/ after adding the required inputs), PREV (prepared residual directory with inputs, prepare.py and provenance.json), and ORIG (completed double analysis with features, jobs, logs, inputs.json and results/summary.npz). Use the same authorized source data, transformations, model and versions as those analyses. The preparation and analysis scripts check the specific input and code digests. New environments may require re-establishing provenance. Record changes separately. Never disable the checks or run Python with assertions disabled.

    "$PYTHON" -u analyze.py A > analysis_A.log
    bash run.sh GPU-UUID-1 GPU-UUID-2
    bash score.sh

Replace example arguments with the assigned healthy CUDA UUIDs. Each case uses nine workers per device. Allow sufficient device memory or adjust concurrency separately. Check exit flags and verification logs for all five cases. The score script waits for the training logs. Run it only after successful training. The 450 cases per setting are held-out intersections, each with internal selection and a refit. A was previously computed. Four more settings add 1,800 intersections. Matched exposure balances cell counts, with no claim to match donor identities or missing-label counts. The lineage controls use predictions, including a single fixed permutation. They are descriptive comparisons. See PLAN.md for eligibility, signs and estimands.
