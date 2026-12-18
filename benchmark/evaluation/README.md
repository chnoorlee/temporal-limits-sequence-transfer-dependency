# Cancer dependency benchmark: regularization, gene ranking and held-out donors

Yongzhi Li (李永志). Data and software supplement [v1.8.0](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/tag/v1.8.0). The underlying benchmark and sequence representations have a [separate archive for v1.7.0](https://doi.org/10.5281/zenodo.25123270). The DOI for that version does not cover this supplement.

## What changed

The earlier grid ended at the winning penalty for all 75 component-split protein language model fits. Widening the search raised the matched ProtT5 ridge estimate from 0.368 to 0.382. The neural head scored 0.464. In the observed-mean decomposition, the estimated within-group contribution to this gap fell from 64.5% to 18.0%. Its interval includes zero. Check the budgets in the ranking tables before using the global score to justify a short list.

With gene components and donors both held out, training only on deviations increased the ProtT5 residual score from 0.00110 to 0.00316 on partition A. The average within-gene correlation was 0.0235. These are retrospective checks of the same screening resource. The 183-model panel is a subset of the 258-model panel. The repeated partitions reuse observations.

## Reuse

Download the evaluation ZIP or preserve all Git file bytes. Run `sha256sum -c SHA256SUMS` in this directory on Linux. Work in a separate writable copy for replay. Some scripts expect an empty output directory or overwrite result tables.

| Directory | Contents and dependencies |
| --- | --- |
| [ridge](ridge/README.md) | Matched and original-roster comparisons, alpha choices and paired intervals. The replay script checks scores and intervals from aggregate arrays. Refitting needs the earlier release. |
| [rank](rank/README.md) | Initial ranking and calibration diagnostics including inner predictions. Download the original DepMap 24Q4 common-essential file separately. |
| [decision](decision/README.md) | Updated gain decomposition, fixed budgets, matched transfer and calibration. Set COMMON to the downloaded list and BENCHMARK to the earlier release's benchmark directory. |
| [residual](residual/PLAN.md) | Earlier residual analysis in cells with training labels on other genes. Includes summaries and analysis scripts. |
| [double](double/PLAN.md) | First joint crossed model, partition A. Includes the original summary and earlier conditional controls. |
| [crossed](crossed/README.md) | Matched cell exposure, two additional donor partitions, residual-only training and cell ranking. The interval replay needs only NumPy, replay.py and results/component_sums.npz. |
| [figcode](figcode/updated.py) | Diagnostic plotting code for the updated comparisons. Use Python with NumPy, pandas and Matplotlib. Plots go to source/figures in the working copy. |

Raw screening and cell-profile matrices, donor linkage files, per-cell predictions, weights and private working files are excluded. Reconstructing the full training environment or checking individual predictions needs separately obtained inputs. See the [source descriptions](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/tree/v1.7.0-reproducibility#data-and-licensing), including [DepMap](https://depmap.org/portal/data_page/?tab=allData) and [UniProt](https://www.uniprot.org/). Provider terms continue to apply. The MIT license covers project software. Original derived artifacts are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) subject to provider terms.

The plans were recorded after earlier outcomes had been seen. Their checksums identify files and do not provide independent time stamps. In public copies we removed machine names and replaced selected host defaults with environment variables. See [packaging.tsv](packaging.tsv) for both hashes of each changed file. Some historical run receipts record the pre-packaging hashes. Supply DEPPROJ, PREV, ORIG and PYTHON explicitly for training as described in the crossed notes. Raw inputs remain subject to the original digest checks.

OpenAI Codex assisted with implementation, analysis, numerical checks, diagnostic plotting and documentation. These materials are shared for verification. They do not attest to final manuscript approval or independent external validation.
