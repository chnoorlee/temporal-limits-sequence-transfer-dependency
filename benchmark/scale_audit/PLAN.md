# Reanalysis of the single-seed ESM-2 diagnostic fits, 13 December 2026

Internal retrospective plan. Previous scale summaries and the nine-fit 8M residual score are known. No prospective registration is claimed.

- All four residue-chunked checkpoints at split and training seed 42. Verify original hashes, genes, components, targets, training means and cell identities against the 30% identity and 80% coverage split. No new selection or training.
- Check seven gene-mean MSE and R² values per size and paired adaptive minus selected and adaptive minus static contrasts, plus MSE gain over the training reference.
- New diagnostic. Use the saved full decomposition residuals in all 1,103 models, requiring the same observed values and finite predictions. Exclude missing measurements. Report 1 minus summed squared error divided by summed squares of target deviations around each gene mean. Include the paired 650M minus 8M contrast and the unweighted mean of defined within-gene Pearson correlations. Retain every size and sign. These fits used gene-mean selection. Keep separate from the original nine-fit analysis.
- Use the original component order of first occurrence in the gene manifest. Resample as many components as observed with replacement in 5,000 shared draws from NumPy PCG64 with seed 20261203. Recompute denominators within draws and take 2.5 and 97.5 percentiles. Intervals condition on fits and cell roster and have no multiplicity adjustment. Correlations are descriptive.
