"""Calibrate within each component partition from nested out-of-fold predictions."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from inputs import (HERE, LABELS, MLP, RIDGE, SEEDS, digest, panels, read_oof,
                    require, statuses, write_csv, write_json)
from rank_gain import DRAWS, HEADS, SEED, ci

TYPES = ("raw", "global", "status oracle")


def inner_predictions(folder, split, folds):
    # cube[f, g] only uses a fit withholding outer fold f and the fold of gene g.
    cube = np.full((5, len(folds), 2), np.nan)
    for i, j in combinations(range(5), 2):
        path = folder / f"split{split}-out{i}{j}.npz"
        record = json.loads(path.with_suffix(".json").read_text())
        require(record["sha256"] == digest(path), "inner result checksum")
        require(record["split"] == split and record["withheld"] == [i, j], "wrong withheld pair")
        require(record["validation"] == sorted(set(range(5)) - {i, j})[(i + j) % 3], "validation id")
        require([fit["training_seed"] for fit in record["MLP"]] == SEEDS, "wrong neural seeds")
        with np.load(path) as ar:
            idx = ar["index"]
            np.testing.assert_array_equal(idx, np.flatnonzero(np.isin(folds, (i, j))))
            require(ar["MLP"].shape == (3, len(idx)) and ar["ridge"].shape == (len(idx),), "shape")
            pred = np.column_stack((ar["MLP"].mean(axis=0), ar["ridge"]))
        for outer, inner in ((i, j), (j, i)):
            mask = folds[idx] == inner
            require(np.isnan(cube[outer, idx[mask]]).all(), "duplicate inner result")
            cube[outer, idx[mask]] = pred[mask]
    for f in range(5):
        require(np.isnan(cube[f, folds == f]).all(), "outer result entered calibration")
        require(np.isfinite(cube[f, folds != f]).all(), "incomplete calibration partition")
    return cube


def calibrated(data, folder):
    y = data["target"]
    status = statuses(data["gene"])
    groups = (np.ones_like(status), status, ~status)
    outer = np.stack((data[MLP].mean(axis=1), data[RIDGE]), axis=-1)
    # [split, gene, head, calibration]
    pred = np.full((*outer.shape, len(TYPES)), np.nan)
    pred[:, :, :, 0] = outer
    records = []
    for si, (split, folds) in enumerate(zip(SEEDS, data["fold"], strict=True)):
        cube = inner_predictions(folder, split, folds)
        for f in range(5):
            for h, head in enumerate(HEADS):
                for pos, (name, group) in enumerate(zip(("all", *LABELS), groups, strict=True)):
                    train = (folds != f) & group
                    test = (folds == f) & group
                    x = cube[f, train, h]
                    design = np.column_stack((np.ones(len(x)), x))
                    (a, b), _, rank, _ = np.linalg.lstsq(design, y[train], rcond=None)
                    require(rank == 2, "singular fit")
                    # Independent formula for OLS intercept and slope.
                    centered = x - x.mean()
                    slope = (centered @ (y[train]-y[train].mean())) / (centered @ centered)
                    np.testing.assert_allclose([a, b], [y[train].mean()-slope*x.mean(), slope],
                                               rtol=0, atol=1e-12)
                    mode = 1 if pos == 0 else 2
                    pred[si, test, h, mode] = a + b * outer[si, test, h]
                    records.append(dict(split=split, outer_fold=f, head=head, calibration=TYPES[mode],
                                        line=name, n_train=int(train.sum()), n_test=int(test.sum()),
                                        intercept=a, slope=b))
    require(len(records) == 90 and np.isfinite(pred).all(), "missing calibrated value")
    return pred.mean(axis=0), records


def evaluate(data, pred, panel, ix, y):
    status = statuses(data["gene"][ix])
    masks = (np.ones_like(status), status, ~status)
    p = pred[ix]
    keys, code = np.unique(data["component"][ix], return_inverse=True)
    rng = np.random.default_rng(SEED)
    scores = [[] for _ in masks]

    def r2(mask, counts):
        w, obs = counts[:, mask], y[mask]
        t = w @ (obs**2) - (w @ obs)**2 / w.sum(axis=1)
        err2 = (p[mask].reshape(len(obs), -1) - obs[:, None]) ** 2
        return (1 - (w @ err2) / t[:, None]).reshape(len(w), len(HEADS), len(TYPES))

    for start in range(0, DRAWS, 32):
        draws = rng.integers(0, len(keys), size=(min(32, DRAWS-start), len(keys)))
        counts = np.array([np.bincount(draw, minlength=len(keys)) for draw in draws], dtype=np.int32)
        w = counts[:, code]
        for mask, blocks in zip(masks, scores, strict=True):
            blocks.append(r2(mask, w))

    rows = []
    for group, mask, blocks in zip(("all", *LABELS), masks, scores, strict=True):
        bs = np.concatenate(blocks, axis=0)
        require(np.isfinite(bs).all(), "non-finite calibrated bootstrap")
        point = r2(mask, np.ones((1, len(y))))[0]
        for h, head in enumerate(HEADS):
            for t, mode in enumerate(TYPES):
                obs, estimate = y[mask], p[mask, h, t]
                err = estimate - obs
                np.testing.assert_allclose(point[h, t], 1-err@err/np.sum((obs-obs.mean())**2),
                                           atol=1e-12, rtol=0)
                delta = ci(bs[:, h, t] - bs[:, h, 0])
                rows.append(dict(panel=panel, group=group, n=len(obs), head=head, calibration=mode,
                                 r2=point[h, t], **ci(bs[:, h, t]),
                                 delta_vs_raw=point[h, t]-point[h, 0],
                                 delta_ci_low=delta["ci_low"], delta_ci_high=delta["ci_high"],
                                 pearson=np.corrcoef(obs, estimate)[0, 1],
                                 bias=err.mean(), mae=np.abs(err).mean()))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inner", type=Path, default=HERE / "inner")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    data = read_oof()
    pred, coef = calibrated(data, args.inner)
    rows = []
    for panel, ix, y, _ in panels(data):
        rows.extend(evaluate(data, pred, panel, ix, y))
    write_csv(args.output / "calibration_coefficients.csv", coef)
    write_csv(args.output / "calibration.csv", rows)
    files = [HERE / x for x in ("inputs.py", "inner_fit.py", "rank_gain.py", "calibrate.py")]
    checks = dict(paired_holdouts=30, outer_partitions=15, lines=len(coef), rows=len(rows),
                  bootstrap_draws=DRAWS, seed=SEED, checksum={f.name: digest(f) for f in files},
                  inner_files={f.name: digest(f) for f in sorted(args.inner.glob("*")) if f.is_file()})
    write_json(args.output / "calibration_checks.json", checks)
    print("Verified 30 paired holdouts, 90 affine lines and 54 scores.")


if __name__ == "__main__":
    main()
