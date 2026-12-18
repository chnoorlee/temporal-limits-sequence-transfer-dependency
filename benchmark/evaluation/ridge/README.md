# Sensitivity of the ridge comparison to the penalty grid

The original benchmark selected many penalties at the largest available value.
This retrospective analysis evaluates wider grids on the same folds. Both
releases' outcomes were known before the extension. The follow-up analysis
of the 17,768-gene roster began after the first matched fits. See
`PLAN.md` and `FULL_PLAN.md` for the order and scope of the comparisons.

## Reading the estimates

* `scores.csv`, `contrasts.csv`, `by_seed.csv` and `alpha.csv` cover the matched
  17,765-gene analysis. The later outcomes are averages for the 258-model and
  nested 183-model panels. Their complete-gene rosters contain 17,067 and
  17,489 genes, respectively. All later scores use unchanged 24Q4 predictions
  and training references.
* `full_scores.csv`, `full_contrasts.csv` and `full_alpha.csv` cover the separate
  17,768-gene 24Q4 analysis, including the concatenated representations.
  In both analyses `_old` indicates the four original ridge penalties.
  Unqualified representation names denote the expanded ridge grid. Neural and
  neighbour predictions were held fixed. A contrast is always A minus B.
* Ensembles average predictions and training-fold references over three
  partitions before scoring. Neural predictions also average training seeds.
  R² equals one minus the ratio of prediction to reference squared error sums.
  Paired 95% percentile intervals use the same 5,000 whole-component samples
  for all predictions and both designs within each panel. They condition on
  the fits and cover neither refitting variability nor differences between
  panels. Only the matched 24Q4 component-holdout ProtT5 neural head versus
  expanded ridge comparison was primary for this extension.
* The matched protein embeddings and both concatenated models use unit-length
  protein vectors before fold-specific feature scaling. The standalone 8M
  ridge on the 17,768-gene roster has a different historical pipeline. An
  initial attempt with the matched preprocessing failed to reproduce archived
  predictions. Inspection of `_sequence_prediction_grid` showed that its ridge
  branch used unnormalized embeddings, standardization within each training
  fold and LSQR. `legacy8.py` preserves this branch for both grids. Each
  historical comparison checks the old predictions before accepting the
  extended fit. The full-roster 8M concatenation contrast therefore includes
  a preprocessing difference.
* The legacy 8M LSQR check retained the planned absolute tolerance of 1e-7.
  One BLAS thread gave differences above that threshold. After comparing
  thread counts on three archived folds, we used six OpenBLAS threads in
  the original software environment. With the archived penalty choices,
  all 30 held-out vectors then matched exactly. `legacy_replay_check.json`
  records the software, the hash of the historical `run_02/run.json` and
  the largest absolute error on each fold. This check determined numerical
  settings only. The grid search independently selects penalties by inner
  validation and checks the resulting historical predictions again. Floating
  point reductions and LSQR stopping can vary with the BLAS implementation.
* `aac_lower.csv` reports the diagnostic extension to smaller penalties for
  the 21-variable composition and length model. Its results do not replace
  the primary grid. `exposure.csv` reports the number of held-out gene
  positions with a component member in the corresponding outer training set.
  Per-model JSON files record the validation scores, penalties and available
  historical prediction checks. The ProtT5 inner predictions exclude the
  outer fold and a second component fold, for downstream calibration.

## Replay without model fitting

Run `OPENBLAS_NUM_THREADS=1 python replay.py` with NumPy. The script reads
`component_sums.npz`, which contains anonymous component sizes and the
squared-error totals for each model and reference. Keys use
`panel__design__model`, `panel__design__ref` and `panel__size`. The script
forms a matrix of resampling counts, checks every bootstrap draw in
`bootstrap.npz` and `full_bootstrap.npz`, and compares ensemble sample sizes,
MSE, R², paired differences and interval endpoints with the corresponding
CSV files. The absolute tolerance is 1e-10. See `replay_check.json`.
Pearson correlations, individual partitions, penalty selection and the
lower-bound diagnostic require the refit below.

## Refit from released inputs

Use Linux and the package versions in `versions.json`. For the separate
legacy LSQR step, set `LEGACY_PYTHON` to the Python executable in an
environment matching `legacy_replay_check.json` (NumPy 2.5.5). The
remaining fits and the bootstrap use NumPy 2.4.6. Start from the
[versioned benchmark](https://doi.org/10.5281/zenodo.25123270) and its
[v1.7.0 release assets](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/tag/v1.7.0-reproducibility).
The repository's `benchmark/supplements/ASSET_SHA256SUMS` identifies the
embedding and FASTA files. Use a source archive or disable line-ending
conversion. From this directory, specify absolute paths to the unpacked
benchmark, downloaded assets, a new empty destination and the legacy interpreter.

~~~bash
export BENCHMARK=/path/to/repository/benchmark
export ASSETS=/path/to/release/assets
export WORK=/path/to/empty/destination
export LEGACY_PYTHON=/path/to/legacy/environment/bin/python
export RUNTIME="$WORK/runtime"
mkdir -p "$WORK/refit" "$RUNTIME/data/processed" "$RUNTIME/supplemental_prott5/matched"
cp *.py *.sh PLAN.md PLAN.sha256 FULL_PLAN.md FULL_PLAN.sha256 "$WORK/refit/"
cp "$ASSETS"/esm2_*_residue_chunked.{npy,names.txt} "$ASSETS/gene_seqs.fa" "$RUNTIME/data/processed/"
cp "$ASSETS/matched_prott5.npz" "$RUNTIME/supplemental_prott5/matched/"
# The original genes.txt is the same ordered roster with CRLF line endings.
sed 's/$/\r/' "$ASSETS/esm2_t6_8M_residue_chunked.names.txt" > "$RUNTIME/data/processed/genes.txt"
cd "$WORK/refit"
bash run.sh
bash full.sh
python sufficient.py
OPENBLAS_NUM_THREADS=1 python replay.py > replay_check.json
~~~

The scripts use exclusive output creation. Keep published files separate
from the new run. Compare the generated `inputs.json`, `full_inputs.json`
and `legacy_inputs.json` with the published receipts to verify input and code
identity. The full-roster prediction hash in `full_inputs.json` refers to
`BiB_revision_20261206/Evidence/supplemental_baselines/run_02/predictions.npz`
under `BENCHMARK`. The historical code hash in `legacy_inputs.json` refers to
`DepPLM-paper/code/run_family_inductive_experiment.py` there. The analysis
uses previously released gene-level aggregates and sequence representations.
No raw cell-by-gene matrices or donor linkage records are needed.
