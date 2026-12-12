# Four-scale ESM-2 Ridge sensitivity analysis on DepMap 24Q4

This retrospective analysis compares frozen ESM-2 representations at 8M, 35M, 150M and 650M parameters using the same 17,765 genes, 11,574 sequence components and three component splits as the matched S18 benchmark. The target is the mean gene effect across the 1,103 development cell models. Each representation uses its final layer and a separately tuned Ridge head. The [protocol](protocol.md) specifies the inner and outer folds, penalty grid, acceptance criteria and paired intervals.

## Reproduce scores and paired intervals

From the repository root, with Python 3.11+ and NumPy, run the following command. Both input archives are in the repository. The script independently recalculates the scores and all three paired intervals and checks their values against the two distributed CSVs.

```sh
python benchmark/scale_ridge/verify_scores.py benchmark/scale_ridge/results benchmark/BiB_revision_20261206/Evidence/prott5/run_01/predictions.npz
```

The program checks the prediction checksum, S18 alignment and endpoint predictions, verifies both tables at absolute tolerance 10⁻¹² and prints a JSON verification summary. [Scores](results/scores.csv) gives R², mean squared error and Pearson correlation for each size on each split and for the per-gene consensus. [Paired adjacent contrasts](results/paired_adjacent_contrasts.csv) gives the consensus R² difference for each adjacent pair and a nominal 95% interval from 5,000 paired resamples of whole components (seed 260206). Larger minus smaller defines the sign. The intervals condition on the observed components, fits and cell models. The analysis covers 24Q4 Ridge predictions only.

The `results/predictions.npz` arrays are `gene`, `component`, `target` (one entry per gene), `seed`, `method`, `fold` and `reference` (split × gene) and `prediction` (split × gene × method). `reference` contains the corresponding outer-training mean for each gene. `results/selection.json` gives the inner-validation candidates and selected penalty for each of the 60 outer fits. The verification receipt records per-fold component overlap, endpoint prediction differences against S18, matched penalty selections, software versions and input-lock digests.

## Refit from the locked inputs

The two input manifests use the original fitting directory layout. In a separate working directory `ROOT`, arrange the inputs as follows.

| Directory under `ROOT` | Input source |
|---|---|
| `code/` | Start with the repository's [code](../../code/) and overlay the [lock-matching modules](../DepPLM-paper/code/). |
| `results/family_holdout_v1/identity_30/` | Copy the [primary fold manifest](../DepPLM-paper/results/family_holdout_v1/identity_30/fold_manifest.tsv). |
| `supplemental_baselines/` | Copy the [archived fitting and scoring code](../BiB_revision_20261206/Evidence/supplemental_baselines/). |
| `supplemental_prott5/` | Copy the [S18 archive](../BiB_revision_20261206/Evidence/prott5/), including `matched/`, `run_01/` and `LOCK.sha256`. Restore `matched/matched_prott5.npz` from the [release](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/download/v1.7.0-reproducibility/matched_prott5.npz) or from the official 2026_04 human reference-proteome FASTA and HDF5 using the linked [matching instructions](../README.md#fitting-from-provider-inputs). The S18 input lock checks this file even though the four Ridge fits use ESM-2 features. |
| `data/processed/` | Reconstruct the 24Q4 target matrix, gene and cell-model rosters and matched FASTA from provider inputs with the [preprocessing code](../../code/02_preprocess.py), or restore their hash-matching copies. Add each of the four residue-chunked ESM-2 caches and ordered name files. The [release assets](../supplements/) contain the study FASTA, all four arrays and their row rosters. For 35M and 150M, the original extraction manifests are also required at the exact hashes in `inputs.sha256`. |

The added sizes used [ESM-2 35M](https://huggingface.co/facebook/esm2_t12_35M_UR50D/tree/6fbf070e65b0b7291e7bbcd451118c216cff79d8) and [ESM-2 150M](https://huggingface.co/facebook/esm2_t30_150M_UR50D/tree/a695f6045e2e32885fa60af20c13cb35398ce30c). The extractor pooled final-layer residue embeddings in windows of up to 1,022 residues with 128-residue overlap and inverse-coverage weighting. The [extraction code](../../code/embed_esm_scale.py) records the model snapshot, extraction settings and local provenance in each manifest. A fresh extraction on another host can give a different manifest even if the ordered vectors match. The public extraction summary omits local paths. Replaying the exact locked fitter requires the original 35M and 150M extraction manifests, which are outside the release. These requirements apply to refitting. The score replay uses only files in this repository.

Use the numerical Python environment recorded in `results/verification.json` with the dependencies of the imported original fitting modules. Keep this directory's protocol, fitter and lock files together. From the repository root run:

```sh
python benchmark/scale_ridge/run_scale_ridge.py --root /path/to/ROOT --out replay_scale_fits
```

The output directory must be new. `analysis.sha256` binds the original protocol, executable and `inputs.sha256`; `lock_receipt.json` contains the workstation-recorded pre-fit timestamp and digest. The previous S18 endpoint scores and single-split pilot were known at protocol lock.
