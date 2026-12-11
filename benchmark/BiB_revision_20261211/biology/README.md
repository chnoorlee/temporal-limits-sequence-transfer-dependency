# Reproduce the common-essential and GO analyses

The protocol and its checksum identify the analysis specified before calculating the new estimates. All published outputs refer to existing out-of-fold predictions. The extracts do not contain donor or cell-line records. The required environment was Python 3.14.3 with NumPy 2.4.4, pandas 2.3.3, SciPy 1.17.1 and PyArrow 23.0.1.

## Input provenance

- The archived prediction and observed gene-mean inputs and historical GO results are from commit `af26b6efbcf8b6696c28fa862526067b0556765a` of the [benchmark repository](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/tree/af26b6efbcf8b6696c28fa862526067b0556765a). The five relative paths and SHA-256 checksums are in `input_hashes.json`.
- Broad DepMap's **DepMap 24Q4 Public**, version 1, provides the inferred common-essential list, under CC BY 4.0. The file has publisher MD5 `545edef0d377f252db6e5e675201bd77`. Use the original unmodified list, including symbols with Entrez identifiers. [Dataset and attribution](https://doi.org/10.25452/figshare.plus.27993248.v1) · [Download the list](https://ndownloader.figshare.com/files/51064916) · [Licence](https://creativecommons.org/licenses/by/4.0/)
- Open Targets Platform release 26.09 provides three target shards for the symbol and GO Biological Process mapping. The separate GO table supplies the term labels for all 2,568 tested terms. Full source Parquet tables can be retrieved directly from EMBL-EBI. [Target annotations](https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.09/output/target/) · [GO table](https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.09/output/go/00000000.parquet) · [Open Targets licence](https://platform-docs.opentargets.org/licence)

## Run

From the directory containing this README, with Git, curl, and Python available, the following POSIX-shell commands fetch the fixed sources and run the complete analysis. Point `--repo` to an existing checkout of the same commit to reuse a local copy. The script verifies each input's SHA-256 hash before analysis.

```sh
git clone https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency.git benchmark-repo
git -C benchmark-repo checkout af26b6efbcf8b6696c28fa862526067b0556765a
python -m pip install numpy==2.4.4 pandas==2.3.3 scipy==1.17.1 pyarrow==23.0.1
mkdir -p inputs/targets
curl -fLsS https://ndownloader.figshare.com/files/51064916 -o inputs/common_24Q4.csv
curl -fLsS https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.09/output/go/00000000.parquet -o inputs/go.parquet
python -c "import json, pathlib, urllib.request; names=json.loads(pathlib.Path('input_hashes.json').read_text())['target']; base='https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.09/output/target/'; [urllib.request.urlretrieve(base+n, pathlib.Path('inputs/targets')/n) for n in names]"
python run_diagnostics.py --repo benchmark-repo --target-dir inputs/targets --go-terms inputs/go.parquet --common-24q4 inputs/common_24Q4.csv --out reproduced
```

`status_scores.csv` gives counts and performance for each predictor, endpoint and status. `status_decomposition.csv` separates the between- and within-status contributions to squared-error gain relative to the overall observed mean. `status_mapping.csv` records unrepresented symbols from the 24Q4 list. No release-verified Strongly Selective labels or 26Q3-native status list were available in the analysis. The frozen 24Q4 categories are used in every panel.

`go_full.csv` reports all tested terms, including zero hits. `go_figure.csv` provides the matched terms for Figure 4. `go_tail_membership.csv` and `go_tail_overlap.csv` describe membership and agreement between models. `go_terms_of_interest.csv` contains the four terms specified in the protocol across all four tails. `go_audit.json` records the number of historical rows exactly reproduced within numerical tolerance, the matched universe and correction family. All GO term labels refer to the Open Targets 26.09 vocabulary. The adjusted probabilities quantify enrichment within each model's tail. These tests do not establish a difference between the two models' enrichment statistics.
