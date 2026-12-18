"""Cross-fitted affine lines on expanded ridge, checked against original MLP diagnostics."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from metrics import EXPANDED, HERE, INNER, RANK, RIDGE_DIR, aligned, inp
import calibrate as prior


def validate_inner(data):
    path = RIDGE_DIR / "prott5_inner.json"
    with path.open() as source:
        record = json.load(source)
    inp.require(record["prediction"] == inp.digest(INNER), "inner hash")
    inp.require(len(record["jobs"]) == 30, "inner job count")
    pairs = {(seed, i, j) for seed in inp.SEEDS for i, j in combinations(range(5), 2)}
    for job in record["jobs"]:
        i, j = job["held_out"]
        pairs.remove((job["seed"], i, j))
        inp.require(job["validation"] == sorted(set(range(5)) - {i, j})[(i + j) % 3],
                    "inner validation assignment")
    inp.require(not pairs, "missing inner fit")
    with np.load(INNER) as hold:
        aligned(hold, data)
        cube = hold["inner"]
    expected = data["fold"][:, None, :] != np.arange(5)[None, :, None]
    np.testing.assert_array_equal(np.isfinite(cube), expected)
    inp.require(np.isnan(cube[~expected]).all(), "populated test positions")
    return cube


def score(data):
    with np.load(EXPANDED) as new:
        aligned(new, data)
        raw = new["prediction"]
    inner = validate_inner(data)
    y = data["target"]
    status = inp.statuses(data["gene"])
    pred = np.full((3, len(y), 3), np.nan)
    pred[:, :, 0] = raw
    records = []
    for s, folds in enumerate(data["fold"]):
        for fold in range(5):
            for i, (name, m) in enumerate(zip(("all", *inp.LABELS), (np.ones_like(status), status, ~status),
                                              strict=True)):
                train = m & (folds != fold)
                test = m & (folds == fold)
                x = inner[s, fold, train]
                obs = y[train]
                centered = x - x.mean()
                slope = centered @ (obs - obs.mean()) / (centered @ centered)
                intercept = obs.mean() - slope * x.mean()
                design = np.column_stack([np.ones(len(x)), x])
                line, _, rank, _ = np.linalg.lstsq(design, obs, rcond=None)
                inp.require(rank == 2, "singular regression")
                np.testing.assert_allclose(line, [intercept, slope], rtol=0, atol=1e-12)
                mode = 1 if i == 0 else 2
                inp.require(np.isnan(pred[s, test, mode]).all(), "duplicate assignment")
                pred[s, test, mode] = intercept + slope * raw[s, test]
                records.append(dict(split=inp.SEEDS[s], outer_fold=fold, head="Ridge+",
                                    calibration=prior.TYPES[mode], line=name, n_train=train.sum(),
                                    n_test=test.sum(), intercept=intercept, slope=slope))
    inp.require(len(records) == 45 and np.isfinite(pred).all(), "calibration incomplete")
    original, _ = prior.calibrated(data, RANK / "inner")
    # Reuse the existing paired bootstrap evaluator in the original [MLP, ridge] order.
    updated = np.stack((original[:, 0, :], pred.mean(axis=0)), axis=1)
    rows = []
    for panel, ix, target, _ in inp.panels(data):
        rows.extend(prior.evaluate(data, updated, panel, ix, target))
    with (RANK / "results/calibration.csv").open() as old:
        previous = list(csv.DictReader(old))
    errors = []
    for row, before in zip(rows, previous, strict=True):
        for key in ("head", "group", "panel", "calibration"):
            inp.require(row[key] == before[key], "order mismatch")
        if row["head"] == "MLP":
            for key in ("r2", "ci_low", "ci_high", "delta_vs_raw", "delta_ci_low", "delta_ci_high"):
                errors.append(abs(row[key] - float(before[key])))
        else:
            inp.require(row["head"] == "Ridge", "unexpected calibration label")
            row["head"] = "Ridge+"
    inp.require(len(errors) == 162 and max(errors) < 1e-12, "calibration mismatch")
    return rows, records, max(errors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results")
    out = parser.parse_args().out
    out.mkdir(exist_ok=True)
    data = inp.read_oof()
    rows, records, diff = score(data)
    inp.write_csv(out / "calibration.csv", rows)
    inp.write_csv(out / "coefficients.csv", records)
    files = [Path(__file__), HERE / "metrics.py", EXPANDED, INNER, RIDGE_DIR / "prott5_inner.json",
             RANK / "calibrate.py", RANK / "results/calibration.csv"]
    checks = dict(previous_max_diff=diff, sha256={p.name: inp.digest(p) for p in files},
                  lines=len(records), scores=len(rows))
    inp.write_json(out / "calibration_audit.json", checks)
    print(checks, flush=True)


if __name__ == "__main__":
    main()
