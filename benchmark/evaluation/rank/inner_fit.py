"""Nested calibration predictions. A paired holdout is reusable in both directions."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

import numpy as np

from inputs import HERE, NEURAL, ROOT, SEEDS, digest, read_oof, require, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=HERE / "inner")
    args = parser.parse_args()
    d = read_oof()
    runtime = Path(os.environ["RUNTIME"]).resolve()
    data_dir = runtime / "data/processed"
    features = runtime / "supplemental_prott5/matched/matched_prott5.npz"
    locked = {k: h for h, k in (line.split() for line in (NEURAL / "LOCK.sha256").read_text().splitlines())}
    paths = {k: ROOT / k for k in locked if k.endswith(".py")}
    for name in ["genes.txt", "cell_lines.txt", "lineages.txt", "gene_effect.npy"]:
        paths[f"DepPLM-paper/data/processed/{name}"] = data_dir / name
    paths["BiB_revision_20261206/Evidence/prott5/matched/matched_prott5.npz"] = features
    base = "BiB_revision_20261206/Evidence/supplemental_baselines/run_baselines.py"
    locked[base] = "525926a369c9fcf613e9aad98e9867f5b2a6fd88812a848484944918bf547984"
    paths[base] = ROOT / base
    for key, path in paths.items():
        require(digest(path) == locked[key], "Incorrect input " + key)

    sys.path.insert(0, str(NEURAL))
    import run_neural as fit
    import run_baselines as ridge
    import run_family_inductive_experiment as experiment
    import torch

    device = args.device
    args.output.mkdir(exist_ok=True)
    provenance = dict(script=digest(Path(__file__)), inputs=digest(HERE / "inputs.py"),
                      files={key: locked[key] for key in paths},
                      python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                      device=torch.cuda.get_device_name(device) if device.startswith("cuda") else device)
    meta = args.output / "execution.json"
    if meta.exists():
        require(json.loads(meta.read_text()) == provenance, "new environment, choose a fresh output directory")
    else:
        write_json(meta, provenance)
    genes = fit.names(data_dir / "genes.txt")
    cells = fit.names(data_dir / "cell_lines.txt")
    lineages = fit.names(data_dir / "lineages.txt")
    retained = np.flatnonzero(np.isin(genes, d["gene"]))
    np.testing.assert_array_equal(genes[retained], d["gene"])
    with np.load(features) as data:
        np.testing.assert_array_equal(data["gene"], d["gene"])
        x = experiment._unit_embeddings(data["matrix"], "ProtT5-XL-U50")
    cohort = SimpleNamespace(genes=d["gene"], cell_ids=cells, n_lineages=np.unique(lineages).size,
                             retained=retained, outcome=np.load(data_dir / "gene_effect.npy", mmap_mode="r"),
                             embeddings=x.astype(np.float32))
    y = fit.gene_mean_targets(cohort.outcome, retained)
    np.testing.assert_array_equal(y, d["target"])
    for split, folds in zip(SEEDS, d["fold"], strict=True):
        for i, j in combinations(range(5), 2):
            key = f"split{split}-out{i}{j}"
            dest = args.output / f"{key}.npz"
            log = dest.with_suffix(".json")
            if log.exists():
                require(digest(dest) == json.loads(log.read_text())["sha256"], "stale result")
                continue
            test = np.isin(folds, (i, j))
            train = ~test
            vf = sorted(set(range(5)) - {i, j})[(i + j) % 3]
            valid = folds == vf
            inner = train & ~valid
            for a, b in ((train, test), (inner, valid)):
                require(not np.intersect1d(d["component"][a], d["component"][b]).size, "component overlap")
            split_masks = (inner, valid, train, test)
            outline = SimpleNamespace(**{k: np.flatnonzero(v) for k, v in zip(
                ("inner_train", "inner_validation", "outer_train", "outer_test"), split_masks, strict=True)})
            grid = ridge.ridge_predictions(x, y, inner, valid, ridge.ALPHAS)
            alpha, selection = ridge.select(grid, ridge.ridge_config, y[valid], y[inner].mean(),
                                             experiment.gene_mean_metrics, experiment._selection_key)
            y_ridge = ridge.ridge_predictions(x, y, train, test, (alpha,))[alpha]
            mlp, logs = [], []
            for seed in SEEDS:
                pred, record = fit.fit_fold(cohort, outline, seed, device)
                mlp.append(pred)
                logs.append(dict(training_seed=seed, selected_grid_index=record["selected_grid_index"],
                                 selected_config=record["refit"]["config"],
                                 selected_epochs=record["refit"]["epochs_executed"],
                                 candidates=[{k: c[k] for k in ["epoch", "config", "validation_metrics"]}
                                             for c in record["candidates"]]))
                print(key, seed, logs[-1]["selected_epochs"], flush=True)
            require(np.isfinite(mlp).all() and np.isfinite(y_ridge).all(), "invalid predictions")
            np.savez_compressed(dest, index=outline.outer_test, MLP=np.stack(mlp), ridge=y_ridge)
            write_json(log, dict(split=split, withheld=[i, j], validation=vf, ridge=selection, MLP=logs,
                                 sizes=[int(mask.sum()) for mask in split_masks], sha256=digest(dest)))
    print("Completed 30 paired holdouts", flush=True)


if __name__ == "__main__":
    main()

