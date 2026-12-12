# ESM-2 650M cosine nearest neighbours

Averaging out-of-fold predictions across three split seeds gave R² 0.302 under component isolation and 0.322 under random gene splits. The random-minus-component difference was 0.020 (paired 95% interval 0.010–0.030). The two designs used the same 17,765 genes. The [protocol](PROTOCOL.md) specifies the inner-validation grid and the whole-component bootstrap. [Full scores](scores.json) and [all 30 fold selections](selection.json).

Run `python replay.py` in this directory. The replay requires Python 3.11+ and NumPy. It verifies the prediction digest, fold-training references, component isolation, and paired interval from the [archived predictions](oof_predictions.npz).

To fit the model, download the residue-chunked ESM-2 650M array and its row roster from the [v1.7.0-reproducibility release](https://github.com/chnoorlee/temporal-limits-sequence-transfer-dependency/releases/tag/v1.7.0-reproducibility). Keep both in the same directory under their release names. Create an empty output directory and run `python fit_knn.py /path/to/esm2_t33_650M_residue_chunked.npy ../simple_oof.npz /path/to/output` from this directory in a complete benchmark checkout. The fitter reuses the [matched split design](../simple_oof.npz) and the [original training and bootstrap modules](../../../BiB_revision_20261206/Evidence/supplemental_baselines/).
