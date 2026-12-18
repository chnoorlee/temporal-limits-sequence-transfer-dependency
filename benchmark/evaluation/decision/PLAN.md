# Retrospective decision and temporal diagnostics, 2026-12-16 project revision

This specification is saved before recalculating the comparisons and intervals below. Previous outcome results, preliminary kNN recoveries and carry-forward point scores were known. Neither replication on new independent data nor prospective registration is implied. Server dates differ from project dates. Use the plan digest only as a content identifier.

## Comparisons

Use the component-holdout predictions on the 17,765-gene universe of the 24Q4 analysis and the fixed matched 26Q3 panels (258 with 17,067 genes, nested subset of 183 with 17,489). Align all by symbol and confirm equivalence of component assignments and outer partitions. Freeze 24Q4 inferred common-essential status for all three panels. The comparator group is unlisted and does not mean selectively essential. Compare ProtT5 MLP (averaged over 3 split × 3 training seeds), weighted kNN (3 splits), expanded-grid ridge (3 splits) and original limited-grid ridge for continuity. Each split defines 5 folds, with training reference computed on the four retained folds. No tuning or fitting on the later outcomes.

## Retrieval and gain

Re-use the earlier rank protocol for precision at 5% within each of the two groups. Include 1% and 10% as sensitivities. For each panel, group and budget choose k = ceil(group size × percent / 100), taking the k most negative predicted means and, separately, the k most negative measured means. Ties use lexicographic symbol order. Count the intersection divided by k, expected precision k / n under uniform sampling, ratio to this expectation, binary NDCG and full-group Spearman correlation. Report paired intervals on precision differences, especially MLP minus expanded ridge and MLP minus kNN. No inference on clinical or experimental success.

For gain analyses use the previous status decomposition. Divide by total variation around the observed panel mean. Between-group contribution B equals between-group variation minus squared group mean biases weighted by group sizes, divided by total variation. Within-group contribution W is the centred pooled R² minus B. Contrast MLP to new ridge and kNN. Preserve the previous comparison to the limited-grid head. Report W gain / total gain with the nonpositive denominator count, warning on unstable ratios. Include a sensitivity by MLP training seed averaged over splits. Repeat the earlier nested affine calibration (global and diagnostic known-status lines) on expanded ridge if inner fits available, checking the original results. Known-status calibration requires information unavailable for unscreened genes.

## Matched temporal transfer

Use each later panel's eligible genes and the three-way intersection for paired temporal comparisons. The reference for R² here is the same per-gene mean of the three 24Q4 outer training means used in the benchmark. Report each 24Q4 score, the later score, and the paired change (later minus earlier) with unchanged genes and predictions. On 26Q3 also use the measured historical 24Q4 mean of each matched gene as a label-informed stability reference. It is ineligible for unscreened genes. It is not a fair competitor for held-out gene prediction. The two later panels overlap and their label processing differs from 24Q4. Cohort shifts cannot be separated from processing changes.

## Uncertainty

Use 5,000 paired whole-component bootstrap resamples per gene set with replacement, sampling as many components as observed, sorting keys and starting NumPy default_rng(260206) afresh per set. Recompute group sizes, ranks, k, means and denominators in each draw. Repeated copies share an occurrence order on both sides of each retrieval. The same component draws pair predictors, groups and compared releases on a fixed gene set. Empirical 2.5% and 97.5% percentiles are descriptive, conditional on these fits, groups, cells, donors and splits. No multiple-comparison correction, cell resampling, refitting or selection by outcome.
