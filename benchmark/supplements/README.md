# Data files for v1.7.0-reproducibility

For the main score checks, start with the [repository instructions](../README.md). The repository contains the held-out predictions, observed gene means and training references. The [release assets](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/tag/v1.7.0-reproducibility) add the frozen protein representations and both manuscript supplements.

## Download and verify

The supplementary files are available individually.

| Download | Contents |
|---|---|
| [Supplementary Data 1 (CSV)](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/download/v1.7.0-reproducibility/Supplementary_Data_1.csv) | Prediction errors by Pfam annotation count and sequence component size, with [column definitions and code](../stratified_errors/). |
| [Supplementary Data 2 (ZIP)](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/download/v1.7.0-reproducibility/Supplementary_Data_2.zip) | Common-essential subgroup scores and variance decomposition, all tested Gene Ontology terms and tail memberships, split comparisons, distance groups and matched neural-head results. See `README.txt` in the [archive](Supplementary_Data_2.zip). |

To obtain every asset with the GitHub CLI, run these commands from the repository root. The second command compares the downloads with the [checksums committed for this version](ASSET_SHA256SUMS). GitHub's automatic source archives cover the repository contents only.

~~~sh
gh release download v1.7.0-reproducibility --repo chnoorlee/temporal-limits-sequence-transfer-dependency --dir assets
(cd assets && sha256sum -c ../benchmark/supplements/ASSET_SHA256SUMS)
~~~

## Frozen protein representations

- **ESM-2.** Each `esm2_*_residue_chunked.npy` array has 17,768 rows. Use its companion `.names.txt` file to identify the genes in order. The 8M, 35M, 150M and 650M models have 320, 480, 640 and 1,280 columns, respectively. The sequence input is `gene_seqs.fa`. The public extraction summary (`esm2_extraction_public.json`) documents all four sizes. The separate [650M manifest](../BiB_revision_20261211/heads/esm650/input_manifest_public.json) supports the matched neural-head analysis.
- **Historical ESM-2 650M.** The [mean-pooling sensitivity analysis](../BiB_revision_20261211/heads/legacy650/) uses `esm2_t33_650M.npy`, `esm2_t33_650M.names.txt` and `esm2_t33_650M.manifest.json`. Its long-protein handling and exact checkpoint revision are unknown. Use the residue-chunked files for the [four-size comparison](../scale_ridge/).
- **ProtT5-XL-U50.** [matched_prott5.npz](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/download/v1.7.0-reproducibility/matched_prott5.npz) contains 17,765 vectors of length 1,024. Matching required agreement on both UniProt accession and sequence. Two accessions lacked embeddings and one sequence differed. The [matching record](../BiB_revision_20261206/Evidence/prott5/matched/) lists these exclusions and source checksums. The extraction script converted the selected float16 vectors to float32.

## Refit the ensemble weights

The [8M](../four_base_inputs/dumps_t6/) and [650M](../four_base_inputs/dumps_t33/) folders each contain five folds for split seed 42 and training seed 42. The script fits static and distance-dependent weights on inner validation predictions, then scores the held-out genes. This step uses Python, NumPy and SciPy and requires no model training or raw cell-level outcomes.

~~~sh
python code/four_base_inner.py --dump-dir benchmark/four_base_inputs/dumps_t6 --out replay_t6.json
python code/four_base_inner.py --dump-dir benchmark/four_base_inputs/dumps_t33 --out replay_t33.json
~~~

Compare the R² values and paired differences with the [original reports](../../results/four_base/). The [training instructions](../README.md#fitting-from-provider-inputs) describe additional inputs for fitting the base models. Some original programs check exact file hashes for machine logs or extraction manifests containing local paths. The public summaries omit these paths and cannot substitute for the original files in those checks.

## Source data and attribution

- **DepMap, Broad Institute.** Obtain development inputs from [DepMap 24Q4](https://doi.org/10.25452/figshare.plus.27993248.v1). To recompute temporal outcomes, download `CRISPRGeneEffect.csv` for release 26Q3 from the [DepMap portal](https://depmap.org/portal/data_page/?tab=allData). The [temporal protocol](../BiB_revision_20261209/Temporal/PROTOCOL.md) identifies the file by size (497,139,964 bytes) and SHA-256 (`1e0c492944a7297c0eda179081a1e81a1cfe41a97628facd7eddbdda1a7504ee`). The [provider's terms](https://depmap.org/portal/terms/) apply. Raw matrices and external donor crosswalks are excluded.
- **The UniProt Consortium.** The study FASTA contains UniProt sequences paired with benchmark gene names. The ProtT5 subset comes from the human reference proteome `UP000005640_9606` in UniProt release `2026_04`, using `per-protein.h5` and the matching reference FASTA. See [UniProt downloads](https://www.uniprot.org/help/downloads) and [CC BY 4.0 attribution terms](https://www.uniprot.org/help/license).
- **Reuse.** Cite the [versioned benchmark](../../CITATION.md) and the original data providers. The authors' [MIT license](../../LICENSE) covers the code. The authors' derived data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), subject to the providers' terms.
