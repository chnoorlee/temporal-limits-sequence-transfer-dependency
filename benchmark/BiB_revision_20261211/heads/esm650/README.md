# Matched neural heads on archived residue-chunked ESM-2 650M and ProtT5

The consensus R² was 0.387 for ESM-2 and 0.464 for ProtT5. The paired ProtT5-minus-ESM-2 difference was 0.076 (95% interval 0.060–0.093). [Results for each split and training seed](by_seed.csv)

The 24Q4 comparison uses the same frozen ESM-2 650M vectors as the four-size ridge benchmark. Both neural heads used the same 17,765 matched genes, 1,103 cell models, folds, hyperparameter grid and training procedure. Five folds were fitted for each of the nine combinations of split and training seeds 42–44. Each gene is scored with the mean of its nine held-out predictions. Resampling whole similarity components gives a paired interval conditional on the fitted models. [Analysis protocol](../PROTOCOL.md) · [Representation provenance](input_manifest_public.json)

## Recalculate the scores

Inside this directory run `python replay.py` with Python 3.11+ and NumPy. The [OOF archive](oof_predictions.npz) contains both sets of held-out predictions on the common gene order, fold assignments, 24Q4 gene means and the split-specific training references. [Consensus and per-seed results](scores.json)

## Training inputs

Obtain the original float32 ESM-2 array and its matching row roster from the [v1.7.0-reproducibility release assets](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/tag/v1.7.0-reproducibility). The [public manifest](input_manifest_public.json) identifies the checkpoint, tokenizer revision, aggregation of overlapping residue windows and SHA-256 hashes for both files. It includes the digest of the original extraction manifest.

To fit the heads, set up the processed DepMap inputs, matched ProtT5 archive and runtime as described in the [benchmark instructions](../../../README.md#fitting-from-provider-inputs). Place `esm2_t33_650M_residue_chunked.npy` and `esm2_t33_650M_residue_chunked.names.txt` in `DepPLM-paper/data/processed/` in the benchmark working copy. In a copy of the [head fitting directory](../) with its `esm650/` job directories absent, run `python fit_heads.py esm650` with CUDA-enabled PyTorch. Each fold directory records the selected configuration and the predictions for its held-out genes. The [score builder](score_exact.py) assembles the completed fold outputs. For this step, place copies of the same two release assets in the fitting directory’s `cache/recovered/` subdirectory together with `input_manifest_public.json` renamed to `esm2_t33_650M_residue_chunked.manifest.json`. The builder reads the output-array and row-roster digests from that manifest. Run `python esm650/score_exact.py` from the fitting directory.

The [historical mean-pooled comparison](../legacy650/) uses a different archived extraction on the same gene roster. [Retrospective transfer scoring](../temporal650/) uses fixed residue-chunked ESM-2 and ProtT5 predictions on two 26Q3 cell-model panels.
