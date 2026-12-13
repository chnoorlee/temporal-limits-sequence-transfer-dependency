# ESM-2 scale analysis and count correction, 13 December 2026

The original [v1.7.0-reproducibility release](https://doi.org/10.5281/zenodo.25123270) included earlier JSON snapshots for t6 (8M), t12 (35M) and t30 (150M) with n_genes set to 1. The saved results predate the revised summary script. They entered version control alongside that later script. The first implementation that wrote the incorrect field is unavailable. We cannot infer the precise expression from the saved summaries.

Running the released [analysis](../../code/scale_analysis.py) on each set of five original prediction archives produced 17,768 genes at all four sizes. Only n_genes differs in these three reports. The t33 (650M) report is unchanged. No point estimates or existing limits changed. [Current summaries](../../results/scale/) and replay/ contain those regenerated reports. The existing DOI and tag still identify the unmodified release.

The SHA-256 hashes of the three superseded files in the tagged Git tree are

    7c9f532a26b3f3982ae7450b817a40075170268df59980a8714f78bfb3ecd14d  results/scale/scale_t6.json
    6a4060d3846bdfbc75ea7b52bfe985d3d56c6e409d967de222d6ecc7a1771463  results/scale/scale_t12.json
    7dc9515083f2143aa61f74b2edd5f34b5d30980d98f5a63b6c0f011c5a493a6d  results/scale/scale_t30.json

## Reproduce without the original fits

Use Python 3.11 or newer with NumPy. Tested on Linux with Python 3.12.3 and NumPy 2.5.5. From this directory in a checkout without newline conversion, run

    sha256sum -c PLAN.sha256
    echo '84e0bd2fc866f4f87e7d4aaad165489390f3561300d48692da0139ce08d9ed7e  inputs/scale_oof.npz' | sha256sum -c -
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python recompute.py reproduced

Compare reproduced/ with verified/. Rounding in the last digits can depend on the numerical libraries. The script checks 28 gene-mean R² values, 28 mean squared errors, eight paired R² differences and four gains in mean squared error with their existing confidence limits. It stops on absolute discrepancies above 1e-12. The component order follows first appearance in the gene manifest. See [the plan](PLAN.md) for the sampling rules. The repository SHA256SUMS covers the package.

## Data and interpretation

- inputs/scale_oof.npz contains 43 gene-level arrays. The shared arrays are gene, component, fold, target, train_mean, n_pairs and truth_ss. Each scale provides seven held-out mean predictions, the residual sum of squared errors and the within-gene Pearson correlation. No cell-level outcomes or predictions are included.
- verified/intervals.csv contains the results in Supplementary Data 3. Columns low and high give marginal 95% paired component-bootstrap percentile limits. The seven mean predictors are method (adaptive three-base), baseline (inner-selected), static_stack, weighted_knn, ridge, knn and mean_only (neural). Baseline and mean_only coincide in these 20 fits. The method_minus rows compare adaptive with the indicated predictor. mse_gain is the reduction relative to the training-mean reference.
- The residual_r2 rows evaluate the full decomposition against zero on the finite cells of each held-out gene. residual_difference is 650M minus 8M. These residual results and the individual predictor intervals extend the archived comparisons. verified/audit.json includes descriptive mean correlations. All scores here use one split and training seed pair (42, 42), with five outer folds per size. The original nine-fit 8M consensus is separate. The intervals condition on the fitted predictions and the 1,103 cell models, with no adjustment for multiple comparisons.
- inputs/inputs.csv identifies the 20 prediction archives and completion records by digest. The original per-cell archives are not part of this distribution. To verify the reduction with access to those files, set FITS to their diagnostic_scales directory and run

      python extract.py "$FITS" ../.. rebuilt
      python recompute.py reproduced --data rebuilt/scale_oof.npz

  Each fold is checked against the archived split and roster. To replay the original summaries separately with the original analysis environment, run

      for s in t6 t12 t30 t33
      do
          python ../../code/scale_analysis.py --scale-root "$FITS/scale_$s" --scale "$s" --outdir replay_check
      done

AI assistance included implementation and review of the verification code and documentation using OpenAI Codex (GPT-6).
