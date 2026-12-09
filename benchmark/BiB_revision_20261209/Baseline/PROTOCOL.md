# Pfam profile-HMM annotation control for the 24Q4 benchmark

This additional retrospective benchmark asks how much of the sequence-associated mean gene-dependency signal can be recovered using established protein-family and domain annotations. Use the fixed previously reported 17,765-gene cohort and its 1,103-cell-model Chronos gene means, 30% identity and 80% coverage sequence components, and original five outer folds for split seeds 42, 43 and 44. Reuse archived held-out predictions for all four earlier heads on that exact cohort and verify their hash, coverage and rederived scores.

## Representation

Read the canonical human reference proteome UP000005640_9606 flat file from UniProt release 2026_04. Verify the publisher MD5 and size against the release metalink. Require a unique primary accession and exact entire sequence identity between each selected benchmark gene and its UniProt record. Require identity with the prior match manifest for all 17,765 genes, stopping if any record fails. Parse the canonical UniProtKB Pfam DR cross-references only. Each signature is encoded as a single binary indicator, regardless of the number of domain hits. Genes with exact sequence matches and no Pfam cross-reference retain all-zero signatures. Discard no rows based on annotation availability or outcome. Record accession, sequence SHA-256 and complete Pfam signature list per gene. Report Pfam coverage and shared-signature exposure across folds.

## Estimation and evaluation

Within each original outer test fold j, use fold (j+1) modulo five for inner validation. Standardize sparse columns with training-only scales. Fit alpha in {0.1, 1, 10, 100} by maximizing inner R² relative to the inner training mean, then lower MSE, then lower alpha. Use an unpenalized intercept with an LSQR sparse Ridge implementation. Omitting explicit centering from the sparse scaler is algebraically equivalent to centering with the free intercept. Refit the selected alpha on the four original outer-training folds. Check that training and held-out sequence components are disjoint and that the reference equals the original mean training-gene response. Average the three held-out predictions and reference estimates per gene before computing R², MSE and Pearson r. Compute nominal 95% paired intervals for all four comparisons via 5,000 whole-sequence-component resamples with the original bootstrap seed. Also report results by split seed. Publish any negative or null result.

The baseline consumes public sequence-derived profile-HMM family/domain annotations. It adds neither structural coordinates nor cell-state measurements. Full-length component isolation can retain shared domain signatures across folds. The current annotation release is used for a retrospective representation comparison on 24Q4, and makes no statement about release-date or independent external generalization.

## Sources

- [UniProt reference-proteome file directory and release metalink](https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/reference_proteomes/Eukaryota/UP000005640/). The verified flat file was obtained from the listed [Expasy mirror](https://ftp.expasy.org/databases/uniprot/current_release/knowledgebase/reference_proteomes/Eukaryota/UP000005640/UP000005640_9606.dat.gz).
- [UniProtKB format and Pfam cross-reference conventions](https://web.expasy.org/docs/userman.html).
- [Pfam profile HMMs](https://doi.org/10.1093/nar/gkaa913) and [UniProt resource paper](https://doi.org/10.1093/nar/gkae1010).

