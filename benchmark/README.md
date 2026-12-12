# Reproducing the benchmark

Run the following commands at the repository root. The first command requires only Python 3.11+ and NumPy. It checks 25 out-of-sample R² values against the full-precision reports. This includes both 24Q4 splitting schemes, the matched Pfam and protein representation comparisons, and both 26Q3 neural-head comparisons.

~~~sh
python benchmark/replay_scores.py
python benchmark/figures/build_figures.py
~~~

The second command uses Matplotlib and the supplied source TSVs to render figures 2 and 4 as PDF and PNG in [figures](figures/). To reaggregate the temporal targets directly from the provider file, install NumPy, pandas and SciPy and pass the canonical 26Q3 file. Limit numerical-library threads on memory-constrained machines. In PowerShell, set `$env:OPENBLAS_NUM_THREADS='1'` and `$env:OMP_NUM_THREADS='1'` before running Python.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark/replay_scores.py --raw /path/to/26Q3/CRISPRGeneEffect.csv
~~~

The raw replay checks the file identity, 258/183/75 rosters, 258-model historical means and gene alignment. It reaggregates both temporal panels and verifies their gene-level mean outcomes and R². The 183 ModelIDs were absent from the full 24Q4 gene-effect matrix. All 258 were absent from the processed 1,103-model 24Q4 development panel. Both panels come from DepMap. [Source and freeze specification](BiB_revision_20261209/Temporal/PROTOCOL.md)

## Release files

The [data guide](supplements/) links the supplementary files and frozen representation matrices, documents the raw 26Q3 input and gives commands to refit the ensemble weights using the ten archived folds.

## Split comparisons, subgroup analyses and model coverage

[Random split comparisons and portable replay](BiB_revision_20261211/heads/) cover ProtT5 Ridge, weighted cosine neighbours, the two-layer neural head and two direct-alignment controls. [Common-essential strata and GO enrichment](BiB_revision_20261211/biology/) include complete testing families and both models’ gene-level tail memberships. [Model rosters and distance to training genes](BiB_revision_20261211/methods/) document the 75/183 distinction and report scores for both heads in the same distance quartiles.

Regenerate the four manuscript figures from the repository root.

~~~sh
python benchmark/figures/fig1_design.py
python benchmark/figures/build_figures.py
python benchmark/figures/make_scale_figure.py
~~~

## Numerical records

| Analysis | Protocol, source and data |
|---|---|
| Random and component splits, AAC, dipeptides and ESM-2 | [Fitting, scoring, predictions and full-precision report](BiB_revision_20261206/Evidence/supplemental_baselines/) |
| Exact sequence match and ProtT5 versus ESM-2 Ridge | [Matching, fitting, release metadata and results](BiB_revision_20261206/Evidence/prott5/) |
| Single-seed ESM-2 size and four-base temporal extension | [Frozen predictions, scoring code and public metrics](BiB_revision_20261206/Evidence/Temporal_26Q3/) |
| Three-split 24Q4 ESM-2 Ridge scale sensitivity on the matched S18 cohort | [Four-scale predictions, tuning records and paired interval replay](scale_ridge/) |
| UniProt/Pfam representation | [Code, release metadata, match manifest, predictions and report](BiB_revision_20261209/Baseline/) |
| ProtT5 neural mean head | [Protocol, code, all 45 fold receipts and out-of-fold predictions](BiB_revision_20261209/Neural/) |
| ESM-2 650M cosine nearest neighbours under random and component splits | [Nested validation selections, predictions and paired interval replay](BiB_revision_20261211/heads/knn650/) |
| Matched ESM-2 650M and ProtT5 neural heads on 24Q4 and both 26Q3 panels | [Component-disjoint training grid](BiB_revision_20261211/heads/esm650/) and [retrospective fixed-prediction scoring](BiB_revision_20261211/heads/temporal650/) |
| Matched neural heads on 24Q4, historical mean-pooled ESM-2 650M versus ProtT5 | [45 component-held-out fits, per-seed results and score replay](BiB_revision_20261211/heads/legacy650/) |
| 258/183 sensitivity and cross-model comparisons | [Original campaign and matched Ridge](BiB_revision_20261209/Temporal/) and [matched neural head](BiB_revision_20261209/Neural/Temporal/) |
| 24Q4 errors by Pfam annotation count and sequence component size | [Supplementary Data 1, column definitions and reproduction command](stratified_errors/) |
| Blinded feasibility checks for external CRISPR cohorts | [Protocols and dated decision summaries](eligibility/) |

The eligibility folders contain the protocol and the decision record for each search. Additional working documents mentioned in the historical decision records, including donor crosswalks, are outside this distribution. Both 8 December 2026 searches stopped before independent outcome scoring. The 183-model subset was scored on 9 December 2026 as a within-DepMap sensitivity analysis.

## Replaying the original temporal scoring and uncertainty estimates

Use a new output filename. The example below replays the original historical campaign and the matched Ridge comparisons including paired component bootstrap intervals. It uses the checksum-verified canonical raw file and the original analysis code.

~~~sh
BASE=benchmark/BiB_revision_20261206/Evidence
NEW=benchmark/BiB_revision_20261209
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$NEW/Temporal/score.py" \
  --bundle "$BASE/Historical_Round4/Reproducibility_Bundle.zip" \
  --ridge "$BASE/prott5/run_01/predictions.npz" \
  --raw /path/to/26Q3/CRISPRGeneEffect.csv --output replay_26q3.json
~~~

To replay the original neural temporal scorer, copy the entire `benchmark/` directory to a separate working directory with its subdirectories intact. In the copy, move `BiB_revision_20261209/Neural/Temporal/scores.json` and `panel_predictions.npz` to a separate comparison folder. Run `python BiB_revision_20261209/Neural/Temporal/score_neural_temporal.py score --raw /path/to/26Q3/CRISPRGeneEffect.csv` from the copied directory. The input filename, hashes, reference Ridge scores and original historical ZIP identity are checked by the scorer.

The historical ZIP reproduces the 158 members of the already public [round 4 repository](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/tree/v1.3.0-round4) with the original byte layout required by the archived neural scorer. Its earlier metadata and deposit templates apply only to that historical snapshot. The [current citation](../CITATION.md) identifies this version.

## Fitting from provider inputs

The original fitting programs and analysis locks retain their historical paths. Fitting uses scikit-learn for Ridge models, h5py for ProtT5 input and PyTorch for the neural heads. Use a separate working copy for fitting. Generate the processed 24Q4 inputs (including the FASTA, matrix, gene roster, cell roster and lineages) according to the [processing code](../code/02_preprocess.py) and study protocol. Place them in `DepPLM-paper/data/processed` beneath the working copy of `benchmark/`. The bytes and sequence order must match the corresponding locks. Complete the runtime code in `DepPLM-paper/code` using the repository's [code](../code/) directory, preserving the eight archived lock-matching modules supplied in the working copy. The identity-30 fold manifest is included.

- **Pfam Ridge.** Obtain the 2026_04 human UniProt flat file matching the checksums and metalink and place it next to `run_pfam.py`. From the benchmark working directory, use `python BiB_revision_20261209/Baseline/run_pfam.py --project DepPLM-paper --prior-evidence BiB_revision_20261206/Evidence --lock BiB_revision_20261209/Baseline/LOCK.v2.json --out pfam_replay`. The script checks every input and requires a fresh output directory. [Pfam protocol and data source](BiB_revision_20261209/Baseline/PROTOCOL.md)
- **ProtT5 mean head.** Place the [matched ProtT5 matrix](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/download/v1.7.0-reproducibility/matched_prott5.npz) in `BiB_revision_20261206/Evidence/prott5/matched/` under the benchmark working directory. To reconstruct this file independently, obtain the official 2026_04 human FASTA and per-protein HDF5 matching the supplied metalinks. Use the local filenames `UP000005640_9606.fasta.gz` and `uniprot_2026_04_per-protein.h5` respectively. Use `extract_prott5.py --root <processed-project-root> --inputs <prott5-directory> --out <fresh-directory>` and verify the resulting match archive against its [hash record](BiB_revision_20261206/Evidence/prott5/matched/match_audit.json) before placing it in the expected `matched/` directory. From `BiB_revision_20261209/Neural`, run `python run_neural.py verify`. Move the distributed `run/` directory aside in this working copy before running `python run_neural.py fit` followed by `python run_neural.py score` to fit all 45 jobs from scratch. The original fit requires CUDA-enabled PyTorch. Dependencies, software versions and the interpolation-free matching rule are recorded in the job receipts and protocol. [Neural protocol](BiB_revision_20261209/Neural/PROTOCOL.md)
- **Earlier analyses.** The 6 December fitting scripts retain their original study layout and diagnostic replay inputs. The historical random-split lock also binds a first-run machine log, which is outside the public bundle. Its amendment and both lock digests are included. The public 650M temporal summary and preparation receipt omit machine names (suffix `_public.json`), while earlier locks retain the original digests. The supplied predictions, scoring code and compact metrics permit score verification without raw fit logs. [Split amendment](BiB_revision_20261206/Evidence/supplemental_baselines/RUN_AMENDMENT.md)

See the [data and licensing notes](../README.md#data-and-licensing) for provider access. The published gene-level prediction archives contain aggregates and fold references. The [release assets](supplements/) include the study FASTA and the ESM-2 and matched ProtT5 arrays. Obtain raw DepMap matrices and full UniProt source files from their providers. External donor linkage records are excluded.
