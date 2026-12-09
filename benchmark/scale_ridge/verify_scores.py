"""Independently rescore the exported OOF artifact with NumPy; no model inputs required."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def verify(folder, original):
    receipt = json.loads((folder / "verification.json").read_text())
    pred_path = folder / "predictions.npz"
    if digest(pred_path) != receipt["prediction_sha256"]:
        raise ValueError("OOF artifact does not match fit receipt")
    if digest(original) != "77bb9cbf47d1e495326fddb9229782258d1a3c67308fe3c980f15b2f4855ca88":
        raise ValueError("Unexpected S18 prediction archive")
    with np.load(pred_path, allow_pickle=False) as a, np.load(original, allow_pickle=False) as b:
        y, pred, ref = a["target"], a["prediction"], a["reference"]
        for key in ("gene", "component", "seed", "fold"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_allclose(y, b["target"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(ref, b["reference"], atol=1e-12, rtol=0)
        for k in [0, 3]:
            col = list(b["method"]).index(a["method"][k])
            np.testing.assert_allclose(pred[:, :, k], b["prediction"][:, :, col], atol=1e-8, rtol=0)
        models, seeds = list(a["method"]), list(map(str, a["seed"]))
        _, group = np.unique(a["component"], return_inverse=True)
        for i, fold in enumerate(a["fold"]):
            for f in range(5):
                test = fold == f
                np.testing.assert_allclose(ref[i, test], np.mean(y[~test]), atol=1e-12, rtol=0)
                if np.intersect1d(group[test], group[~test]).size:
                    raise ValueError("Component crosses outer fold")
    consensus, baseline = pred.mean(axis=0), ref.mean(axis=0)
    consensus_r2 = []
    score_rows = read_csv(folder / "scores.csv")
    expected = {(s, m) for s in seeds + ["consensus"] for m in models}
    if len(score_rows) != 16 or {(r["split"], r["method"]) for r in score_rows} != expected:
        raise ValueError("Missing or duplicated split/model score")
    max_error = 0.
    for row in score_rows:
        m, s = models.index(row["method"]), row["split"]
        p, r = ((consensus[:, m], baseline) if s == "consensus"
                else (pred[seeds.index(s), :, m], ref[seeds.index(s)]))
        err = np.square(p - y)
        vals = np.array([1 - np.sum(err) / np.sum(np.square(r - y)), err.mean(),
                         np.dot(p - p.mean(), y - y.mean()) /
                         (np.linalg.norm(p - p.mean()) * np.linalg.norm(y - y.mean()))])
        reported = np.array([float(row[k]) for k in ("r2", "mse", "pearson")])
        np.testing.assert_allclose(vals, reported, rtol=0, atol=1e-12)
        if int(row["n"]) != 17765:
            raise ValueError("Wrong score denominator")
        max_error = max(max_error, float(np.abs(vals - reported).max()))
    for p in consensus.T:
        consensus_r2.append(1 - np.sum((y - p) ** 2) / np.sum((y - baseline) ** 2))
    sums = np.array([np.bincount(group, weights=(y - col) ** 2)
                     for col in [*consensus.T, baseline]])
    groups = sums.shape[1]
    draws = np.empty((5000, 3))
    rng = np.random.default_rng(260206)
    for i in range(len(draws)):
        sampled = rng.integers(groups, size=groups)
        weights = np.bincount(sampled, minlength=groups)
        loss = np.sum(sums * weights, axis=1)
        draws[i] = (loss[:-2] - loss[1:-1]) / loss[-1]
    adjacent = read_csv(folder / "paired_adjacent_contrasts.csv")
    if len(adjacent) != 3:
        raise ValueError("Expected all adjacent-size contrasts")
    for i, row in enumerate(adjacent):
        if (row["larger"], row["smaller"]) != (models[i+1], models[i]):
            raise ValueError("Unexpected contrast label")
        lo, hi = np.quantile(draws[:, i], [0.025, 0.975])
        difference = consensus_r2[i+1] - consensus_r2[i]
        np.testing.assert_allclose([difference, lo, hi], [float(row[k]) for k in
                                   ("delta_r2", "ci95_lower", "ci95_upper")], rtol=0, atol=1e-12)
    return {"status": "passed", "verified_scores": len(score_rows),
            "verified_adjacent_bootstrap_contrasts": len(adjacent),
            "maximum_score_difference": max_error,
            "predictions_sha256": digest(pred_path), "s18_predictions_sha256": digest(original)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("s18_predictions", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.results, args.s18_predictions), indent=2))
