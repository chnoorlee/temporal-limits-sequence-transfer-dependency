# Supplementary Data 1. Out-of-fold prediction errors by protein annotation and sequence component size

[Download Supplementary Data 1 (CSV)](Supplementary_Data_1.csv). The table contains 24 rows from the archived DepMap 24Q4 out-of-fold predictions. The three paired comparisons each cover all 17,765 matched genes, four Pfam groups and three component-size groups. These are post hoc descriptive estimates. The strata played no role in training, model selection or calibration.

## Read the table

`comparison` names the two methods in order. The `first` and `second` columns follow that order. For ProtT5, the neural prediction averages nine split-by-training-seed combinations per gene. The Ridge prediction and the outer-training reference each average three split seeds. For each ESM-2 scale (8M and 650M), the comparison uses four-base adaptive and static predictions and their shared outer-training reference, all from split seed 42 and training seed 42.

| Column | Definition |
|---|---|
| `group`, `category` | `all` includes every matched gene. `distinct_Pfam_IDs` counts distinct Pfam IDs recorded for the matched protein (0, 1, 2 or 3+). `full_roster_component_size` counts genes in the sequence component on the original 17,768-gene roster (1, 2–5 or 6+). |
| `genes`, `components` | Number of scored genes and number of distinct sequence components represented in that row. Each grouping covers the 17,765 genes once. A component can contribute genes to multiple Pfam groups. |
| `r2_first`, `r2_second` | Out-of-sample R² for each method, calculated as one minus its squared-error sum divided by the reference squared-error sum on the same genes. Each pair shares its reference. The reference denominator varies by group. |
| `delta_r2` | First method's R² minus second method's R². |
| `mae_first`, `mae_second` | Mean absolute error in gene-effect units. Smaller values indicate closer predictions. |

The common scoring set excludes MUC16, RNASEK and TTN from the original four-base roster. Zero Pfam IDs means no ID was recorded for the matched protein. The Pfam count contains no information about domain order or repeated domain copies. Differences between strata may reflect annotation depth, protein length or the distribution of gene effects. The analysis includes no between-group interaction test or multiple-testing correction.

## Reproduce the table

Use Python 3.10+ and NumPy. Run this command at the root of the repository. All inputs are included in the [fixed benchmark archive](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/tree/d8d4546e9fc194fe1b839800292625f4b298377a/benchmark).

```sh
python benchmark/stratified_errors/describe_strata.py benchmark --output replay_strata.csv
```

The script checks gene order, outcomes, component membership, seed labels and held-out folds, matches Pfam records to genes, and verifies complete coverage within each grouping. It checks the consensus ProtT5 and full-roster four-base R² values against the archived scores with an absolute tolerance of 10⁻¹² before scoring subgroups. The requested CSV is the only output. No model fitting or raw cell-level outcome files are required.
