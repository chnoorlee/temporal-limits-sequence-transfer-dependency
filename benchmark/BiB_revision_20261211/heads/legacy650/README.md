# ESM-2 650M neural head on the historical mean-pooled vectors

This 24Q4 sensitivity analysis uses 17,765 sequence-matched genes and the same 1,103 cell models as the ProtT5 comparison. Five folds held out complete sequence components for each of three split and three training seeds. The resulting nine held-out estimates per gene were averaged before scoring. The historical ESM-2 vectors have a known file digest. The original checkpoint revision and details of long-protein pooling were not recorded for this extraction. The [residue-chunked comparison](../esm650/) uses the ESM-2 vectors from the size benchmark.

The consensus gene-mean R² values were 0.386 for historical mean-pooled ESM-2 and 0.464 for ProtT5. The paired difference (ProtT5 minus ESM-2) was 0.077, with a 95% interval of 0.061 to 0.094 from 5,000 resamples of whole sequence components. [Full precision](scores.json) · [Metrics by split and training seed](seed_scores.csv)

## Recalculate the scores

Run the following command inside this directory with Python 3.11+ and NumPy. It checks both consensus and all nine pairs of seed-specific metrics, the reference fold means and component separation. The paired interval uses the same draw of components for each model.

~~~sh
python replay.py
~~~

The [OOF archive](oof_predictions.npz) provides gene names, component IDs, split assignments, observed 24Q4 mean effects, fold-training means, and the separate prediction arrays for both heads. The [fold records](jobs/) retain the held-out predictions and selection history for each of the 45 new ESM-2 fits. The [protocol](PROTOCOL.md), [preprocessing clarification](IMPLEMENTATION_NOTE.md) and [locked input hashes](lock.json) document the analysis.

## Training inputs

Use the [benchmark setup instructions](../../../README.md#fitting-from-provider-inputs) to reconstruct the processed 24Q4 cohort, matched ProtT5 matrix and fitting environment. Download the original historical vectors, row roster and manifest from the [versioned release](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/tag/v1.7.0-reproducibility) and place them under the benchmark working copy's `DepPLM-paper/data/processed/` with the filenames listed in `lock.json`. The release also supplies the separately named residue-chunked ESM-2 vectors and row roster.

Place a byte-identical copy of the repository's [historical lock](../../../../protocols/diagnostic_lock_t33.json) at `DepPLM-paper/docs/revision_v5/diagnostic_lock_t33.json` within the benchmark working copy. In a copy of this directory with `jobs/` absent, run `python fit_secondary.py` with CUDA-enabled PyTorch. The input check covers the exact embedding, row roster, input FASTA, study inputs and comparator predictions.
