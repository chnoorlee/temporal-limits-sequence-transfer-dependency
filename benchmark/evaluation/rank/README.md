# Within-status ranking, decomposition and calibration of ProtT5 predictions

These exploratory analyses use the existing component-held-out predictions and observed gene means. The 258-model and 183-model panels overlap. The analysis is conditional on this benchmark and on the inferred 24Q4 common-essential list. For formulas, cutoffs, seeds and interpretation see [the analysis plan](PROTOCOL.md). The plan was written after the original status results were known.

## Replay from the archived predictions

Use the [benchmark version v1.7.0-reproducibility](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/tree/v1.7.0-reproducibility) with original file bytes. Download the [Broad DepMap 24Q4 inferred common-essential list](https://ndownloader.figshare.com/files/51064916) from [DepMap 24Q4 Public, version 1](https://doi.org/10.25452/figshare.plus.27993248.v1), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The scripts validate its SHA-256 digest before any analysis. No raw cell-level outcomes or GPU are required for replay.

Run from the directory containing this README. The tested environment used Python 3.12.3, NumPy 2.5.5 and SciPy 1.18.1. Retain the original line endings for checksums. In the commands below the benchmark checkout is a sibling directory called source-repo.

~~~sh
git -c core.autocrlf=false clone --depth 1 --branch v1.7.0-reproducibility https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency.git ../source-repo
export BENCHMARK="$(cd ../source-repo/benchmark && pwd)"
curl -fL https://ndownloader.figshare.com/files/51064916 -o common_24Q4.csv
sha256sum -c PLAN.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python rank_gain.py --output replay
python verify.py --output replay
python calibrate.py --output replay
~~~

The ranking and gain analysis reads the 24Q4 and 26Q3 NPZ archives under BiB_revision_20261209/Neural. It checks all 18 stratum score rows and six decomposition rows against the supplied tables under BiB_revision_20261211/biology/results. These two reference files have the same SHA-256 hashes as biology/status_scores.csv and biology/status_decomposition.csv in the manuscript supplement used for this analysis. The calibration replay uses the supplied inner predictions, identifies exactly which outer folds were excluded and recalculates the coefficients and performance. Results are written to replay. CSV files can be compared against results to numerical tolerance, allowing small differences in floating-point libraries.

## Results

| File under results | Contents |
|---|---|
| retrieval.csv | Group Spearman correlation, observed top-k hits, precision, expected precision, enrichment and binary NDCG for the strongest 1%, 5% and 10% by mean effect. The reported k uses the ceiling in each group. |
| precision5.csv | Top-5% precision and paired MLP minus ridge contrasts, expressed as fractions. |
| decomposition.csv | Contributions to panel-mean R², paired changes and the fraction of the change from the within-group term. The reference for this decomposition is the observed panel mean. The main benchmark instead uses each gene's outer-training reference. |
| training_seed_check.csv | Each MLP training seed averaged over three splits compared with the three-split ridge. |
| calibration.csv | Raw, global and status-oracle affine scores. Each R² uses the observed mean of the indicated panel or stratum. Bias is mean predicted minus observed effect. The oracle uses true screen-derived status on held-out genes, which would be unavailable for unscreened genes. |
| calibration_coefficients.csv | Each of 90 fitted regression lines, with training and test counts. |
| ranking_checks.json | Source hashes, panel sizes and agreement with historical scores. |
| independent_checks.json | A second calculation that expands the resampled genes and explicitly centers predictions and outcomes within each stratum. It checks every reported ranking point estimate and all gain and precision interval endpoints. |
| calibration_checks.json | Inner prediction checksums, dimensions and fit counts. |

All percentile intervals condition on the fitted predictions. The component resampling scheme is shared between the paired heads and status groups within each panel. Additional intervals for calibrated R² and its paired change were calculated as descriptive diagnostics beyond the plan, using the same draws and fixed coefficients. No resampling of cells, refitting, multiplicity correction or selection by the test scores was performed. Positive retrieval enrichment does not demonstrate selective vulnerability, and a positive change in the within-status contribution can occur while both contributions are negative.

## Optional refitting of inner predictions

The supplied inner directory holds one compressed vector archive and one selection record per split and pair of withheld folds. Each archive stores the 24Q4 universe index, the three MLP predictions and ridge prediction. Each vector has two permitted uses. When the first withheld fold is the outer test, only predictions on the second fold enter calibration, and conversely when the second is the outer test. The test gene's prediction used for final scoring always comes from the original archived outer fit. The fit is blind to both withheld folds' outcomes.

Full inner retraining additionally needs PyTorch (tested with 2.8.0+cu128 on a single RTX 4090), the [matched ProtT5 matrix](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/download/v1.7.0-reproducibility/matched_prott5.npz) and the exact 24Q4 preprocessing products named in inner/execution.json. The release's aggregated gene means suffice for score replay. The raw preprocessing products required by the original neural trainer are separate and are not included here. Refitting verifies original input and source checksums and refuses to reuse a conflicting directory.

~~~sh
export RUNTIME=/path/to/preprocessed-project
# RUNTIME/data/processed/{genes.txt,cell_lines.txt,lineages.txt,gene_effect.npy}
# RUNTIME/supplemental_prott5/matched/matched_prott5.npz
python inner_fit.py --device cuda:0 --output fresh_inner
python calibrate.py --inner fresh_inner --output fresh_results
~~~

The fit script can also run sequentially on CPU. The original calculation resumed after switching from one worker to six disjoint workers on the same GPU. The optional fit_lane.py wrapper assigns each held-out pair to a distinct worker by its index modulo the number of workers. The analysis verifies all 30 completed pairs. Exact numerical identity across different devices or training libraries is not assumed.

