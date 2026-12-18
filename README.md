# A homology-controlled benchmark of protein sequence models for cancer dependency prediction

**[v1.8.0 evaluation supplement](benchmark/evaluation/)** · [Download scripts and derived results](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/tag/v1.8.0)

This version adds the expanded regularization search, gene ranking at specified budgets, transfer on identical genes and tests with held-out sequence components and donors. The earlier Zenodo DOI covers the base benchmark only. Consult the [evaluation guide](benchmark/evaluation/README.md) before comparing historical and updated estimates.

Code and derived data for the 24Q4 component-holdout benchmark and the 26Q3 temporal transfer analyses. This release includes gene-level predictions and the frozen reference used in each out-of-sample R² denominator.

- [Zenodo archive of the underlying v1.7.0 data and code](https://doi.org/10.5281/zenodo.25123270)
- [Download v1.7.0-reproducibility embeddings and supplementary data](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/tag/v1.7.0-reproducibility)
- [Check file hashes, identify input arrays and refit ensemble weights](benchmark/supplements/)
- [Reproduce the scores, figures and cohort comparisons](benchmark/README.md)
- [Software citation and fixed version](CITATION.md)
- [Historical ESM-2 campaign](results/campaign/) and [evaluation protocols](protocols/)

## Correction and reproducible interval checks, 13 December 2026

The tagged archive reports n_genes as 1 in three single-seed ESM-2 scale summaries (8M, 35M, 150M). Each used 17,768 genes in 11,577 components. Replaying all 20 original prediction archives changed only these three count fields. The [correction record, per-gene statistics and independent calculation](benchmark/scale_audit/) reproduce the published scale contrasts and include new cell-residual diagnostics at four sizes. The original tag and Zenodo version remain unchanged.

## Data and licensing

The authors' code is available under the [MIT License](LICENSE). Author-generated derived artifacts are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) subject to the original data providers' terms. UniProt records and Pfam cross-references retain their original attribution. Raw DepMap matrices are available from the provider. The benchmark includes gene-level aggregates and public DepMap ModelIDs used to define the temporal panels. External donor linkage records are excluded.

- [DepMap 24Q4](https://doi.org/10.25452/figshare.plus.27993248.v1), [26Q3 downloads](https://depmap.org/portal/data_page/?tab=allData) and [26Q3 release](https://forum.depmap.org/t/announcing-the-26q3-release/4692)
- [UniProt downloads](https://www.uniprot.org/help/downloads) and [UniProt reuse terms](https://www.uniprot.org/help/license)

The [SHA-256 manifest](SHA256SUMS) covers the version's committed file bytes, excluding the manifest itself. Use a checkout with line-ending conversion disabled or the GitHub source archive to verify it with `sha256sum -c SHA256SUMS`.
