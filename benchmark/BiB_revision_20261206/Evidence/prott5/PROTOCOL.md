# ProtT5 cross-family comparison

This retrospective 24Q4 development-cohort comparison asks whether the pan-context mean is recoverable using a second frozen sequence representation. The evaluation is locked before fitting and scoring. It extends the conventional-feature control and retains the original ESM-2 comparisons as separate results.

## Sources and exact matching

The original Zenodo 5047020 candidate files timed out across the available official endpoints, so the comparison uses the official UniProt reference proteome UP000005640_9606 per-protein ProtT5-XL-U50 embeddings and the canonical FASTA from the same UniProt release, 2026_04. Verify the provider metalink release, file sizes and MD5s for both files. Archive each source SHA-256, the match manifest and all dispositions. Include a benchmark gene only if its canonical accession is unique across the benchmark and source FASTA, the entire reference FASTA amino-acid string agrees exactly with the benchmark FASTA, and the same accession has a positive-norm finite 1024-dimensional embedding. The HDF5 manifest is accession-keyed with no per-entry sequence hashes. Exact agreement is verified against the accompanying same-release FASTA.

Official sources

- UniProt Consortium. [UniProt 2025](https://doi.org/10.1093/nar/gkae1010) and [download guide](https://www.uniprot.org/help/downloads).
- [Human ProtT5 embeddings and release metadata](https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/embeddings/UP000005640_9606/) and [human reference proteome FASTA and release metadata](https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/reference_proteomes/Eukaryota/UP000005640/).
- [ProtTrans model reference](https://doi.org/10.1109/TPAMI.2021.3095381).

## Matched heads and folds

Keep the same target (finite Chronos mean across 1,103 24Q4 cell models), component IDs and fold assignments under split seeds 42–44, constructed for the full benchmark and then restricted to the matched cohort. Fold j provides outer tests, fold (j+1) mod 5 provides inner validation, and the other three supply inner training. Refit the selected model on the four outer training folds. Record the selected alpha, validation scores and predictions for every fold. Test and validation components never overlap the training components at the corresponding level.

Use ESM-2 8M, ESM-2 650M, and ProtT5-XL-U50 each with per-protein L2 normalization followed by training-only feature standardization. Retain AAC, dipeptide and log length as the conventional comparator with the same training-only feature standardization. Use the identical Cholesky Ridge head with the same unpenalized intercept and alpha grid {0.1, 1, 10, 100} for all four arms. Select alpha using validation R², MSE and the registered configuration tie-break. This makes the PLM preprocessing more directly comparable than the primary supplemental table, in which the registered standalone ESM-2 8M Ridge reuses raw vectors.

## Endpoints

Pool by averaging the three out-of-fold predictions and three outer-training means per gene. Report R² relative to that gene-specific reference, MSE and Pearson r. Summarize per-seed sensitivity and all six paired contrasts using the same 5,000 paired sequence-component bootstrap replicates as the random-split comparison. Comparisons are descriptive, conditional on these fitted heads and this 24Q4 development cohort. Differences between PLMs include differences in pretraining, released representation precision, and provider embedding pipelines and cannot isolate architectural effects. No 26Q3 outcomes or temporal generalization estimates are inputs or outputs.

