# Decision metrics and a label-informed reference for mean stability

[Plan](PLAN.md) · [Audit of source hashes](results/metrics_audit.json) · [Numerical checks](results/independent_replay.json)

These retrospective analyses use existing predictions and outcomes and new ridge fits on the same benchmark. The later cohorts overlap. Results condition on the observed panels, common-essential status, genes' component assignments and fitted predictions. No interval accounts for learning variation, changes in cell mix or multiplicity.

## Replay

Run in this directory with Python 3.12, NumPy and SciPy. The tested versions are in the audit. No raw cell-level gene effects or GPU are required to recompute these tables from held-out predictions.

1. Obtain the [earlier release](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/tree/v1.7.0-reproducibility) with original bytes. Set `BENCHMARK` to its `benchmark` directory. The required files are the 24Q4 and 26Q3 NPZ archives under `BiB_revision_20261209/Neural/{run,Temporal}` and `BiB_revision_20261211/heads/simple_oof.npz`.
2. Set `COMMON` to the [24Q4 common-essential list](https://ndownloader.figshare.com/files/51064916) from [DepMap 24Q4 Public](https://doi.org/10.25452/figshare.plus.27993248.v1). The program checks all four source hashes.
3. Use the associated `rank` directory for the earlier ranking and calibration functions, prior results and 30 inner-fold prediction files and logs. Use the associated `ridge` directory for `prott5_expanded.npz`, `prott5_inner.npz` and `prott5_inner.json`. When reconstructing the analyses from training inputs, follow those directories' refitting instructions first. Only the last two of these ridge files and the earlier inner predictions are needed specifically for calibration. The directories default to siblings of this directory and can be overridden using `RANK` and `RIDGE_DIR`.

~~~sh
export BENCHMARK=/path/to/v1.7.0-checkout/benchmark
export RANK=/path/to/rank RIDGE_DIR=/path/to/ridge
export COMMON=/path/to/common_24Q4.csv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
sha256sum -c PLAN.sha256
python metrics.py --out replay
python calibration.py --out replay
python verify.py --out replay
~~~

The last command uses four CPU processes. The main calculation checks that the original limited-grid and MLP paired results reappear. Calibration checks all original MLP scores and limits. The separate numerical replay recomputes all 5,000 draws by expanding copies of genes for retrieval and centring predictions and outcomes separately for decomposition. It also checks the matched temporal estimates and intervals from per-draw squared errors. Scripts use local files only.

## Reading the outputs

- `Ridge+` is the expanded-grid ProtT5 ridge, `Ridge` the original grid capped at 100, `kNN` the weighted ProtT5 neighbour predictor and `MLP` the two-layer neural head. Do not treat the archival grid and expanded grid as independent experiments.
- [Retrieval](results/retrieval.csv) gives the top-k definition, count, expected fraction, enrichment, binary NDCG and Spearman correlation. [Precision](results/precision.csv) contains paired intervals. All fractions and differences use units of one. Multiply differences by 100 for percentage points. The primary budget is 5% within each status group. A strictly positive exploratory difference at 10% tells us little about substantially smaller screening budgets.
- [Decomposition](results/decomposition.csv) uses total variation around the panel's observed mean. The within term is a contribution to pooled accuracy after accounting for group mean biases. It differs from the raw group R² in the calibration table. The ratio of within gain to total gain can be outside [0,1] or unstable when the total gain approaches zero. Inspect the signed gains and nonpositive denominator counts before interpreting ratios. [Training-seed sensitivity](results/training_seed_check.csv) compares a neural fit seed averaged over three splits to each comparator averaged over the same splits.
- [Transfer](results/transfer.csv) uses the archived outer-training reference. `panel` matches 24Q4 separately to each later panel and `intersection` uses only genes eligible in all three evaluations. Within each comparison, the predictor, genes and reference are fixed. Change means later R² minus 24Q4 R². `Observed24` uses the same gene's measured 24Q4 mean as a label-informed stability reference, unavailable for genes never screened. It does not measure out-of-gene generalization.
- [Calibration](results/calibration.csv) and [affine lines](results/coefficients.csv) follow the same held-out fold pairs and train-only fitting rules as the original analysis. The score is based on the observed mean of the named group. Status-oracle lines require true 24Q4 status at prediction time. These are diagnostic only. New coefficients are for Ridge+ and MLP results reproduce the earlier calculation.
