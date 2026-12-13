"""Independently recompute paired intervals from the gene-level statistics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

SCALES = ("t6", "t12", "t30", "t33")
METHODS = ("method", "baseline", "static_stack", "weighted_knn", "ridge", "knn", "mean_only")
SEED, DRAWS = 20261203, 5000
HERE = Path(__file__).resolve().parent


def component_totals(x):
    if any(v.shape != (17768,) for v in x.values()):
        raise ValueError("expected one value per gene for every input")
    if (not np.issubdtype(x["fold"].dtype, np.integer)
            or not np.array_equal(np.unique(x["fold"], return_counts=True),
                                  [np.arange(5), [3554, 3554, 3554, 3553, 3553]])
            or not np.issubdtype(x["n_pairs"].dtype, np.integer)
            or x["n_pairs"].sum() != 19458250):
        raise ValueError("unexpected fold sizes or number of observed pairs")
    ids = {}
    which = np.array([ids.setdefault(c, len(ids)) for c in x["component"]])
    n = len(x["gene"])
    if (len(set(x["gene"])) != n or n != 17768 or len(ids) != 11577
            or len(set(zip(which, x["fold"]))) != len(ids)
            or np.any(x["n_pairs"] < 2) or np.any(x["n_pairs"] > 1103)):
        raise ValueError("inconsistent gene or component roster")
    cols = {"n": np.ones(n), "ref": (x["target"]-x["train_mean"])**2, "truth": x["truth_ss"]}
    for scale in SCALES:
        for name in METHODS:
            key = f"{scale}_{name}"
            cols[key] = (x["target"]-x[key])**2
        cols[scale] = x[f"{scale}_error_ss"]
    data = np.column_stack([np.bincount(which, weights=v) for v in cols.values()])
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("invalid sums of squares")
    return list(cols), data


def paired_totals(cols, data):
    # Independent implementation: weights count multiplicity, including repeats.
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = np.empty((DRAWS+1, data.shape[1]))
    draws[0] = data.sum(axis=0)
    for i in range(1, DRAWS+1, 50):
        block = draws[i:i+50]
        m = len(data)
        samples = rng.integers(m, size=(len(block), m))
        weights = np.stack([np.bincount(row, minlength=m) for row in samples])
        block[:] = weights @ data
    parts = dict(zip(cols, draws.T))
    for key in ("n", "truth", "ref"):
        if not np.all(parts[key] > 0):
            raise ValueError(f"nonpositive denominator: {key}")
    return parts


def interval(values):
    if not np.isfinite(values).all():
        raise ValueError("nonfinite replicate")
    low, high = np.quantile(values[1:], [0.025, 0.975])
    return [float(values[0]), float(low), float(high)]


def recalculate(x, reports):
    s = paired_totals(*component_totals(x))
    checks, results = [], []

    def save(scale, label, vector, expected=None):
        stats = interval(vector)
        results.append([scale, label, *stats])
        if expected is not None:
            for k, val in zip(("estimate", "ci_low", "ci_high"), stats):
                checks.append(abs(expected[k]-val))

    for scale in SCALES:
        original = json.loads((reports / f"scale_{scale}.json").read_text())
        if original["n_genes"] != len(x["gene"]) or original["scale"] != scale:
            raise ValueError(f"invalid summary metadata for {scale}")
        for name in METHODS:
            ss = s[f"{scale}_{name}"]
            score = 1 - ss / s["ref"]
            mse = ss / s["n"]
            row = original["methods"][name]
            checks.extend([abs(row["r2"]-score[0]), abs(row["mse"]-mse[0])])
            save(scale, name+"_r2", score)
        candidate = s[scale+"_method"]
        gain = (s["ref"]-candidate)/s["n"]
        save(scale, "mse_gain", gain, original["method_minus_baseline"]["candidate_mse_gain"])
        for label, key in (("baseline", "baseline"), ("static", "static_stack")):
            contrast = "method_minus_"+label
            row = original[contrast]
            if row["n_components"] != len(set(x["component"])):
                raise ValueError("wrong component count")
            delta = (s[scale+"_"+key]-candidate)/s["ref"]
            save(scale, contrast, delta, row["delta_r2"])
            if label == "static":
                np.testing.assert_equal(row["candidate_mse_gain"],
                                        original["method_minus_baseline"]["candidate_mse_gain"])
        save(scale, "residual_r2", 1-s[scale]/s["truth"])
    save("t33-t6", "residual_difference", (s["t6"]-s["t33"])/s["truth"])
    if not np.isfinite(checks).all() or max(checks) > 1e-12:
        raise ValueError("summary or confidence limits mismatch")
    return results, float(max(checks))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="Output directory")
    p.add_argument("--data", type=Path, default=HERE/"inputs"/"scale_oof.npz")
    p.add_argument("--reports", type=Path, default=HERE/"replay")
    args = p.parse_args()
    with np.load(args.data, allow_pickle=False) as source:
        x = dict(source)
    rows, worst = recalculate(x, args.reports)
    meta = {"seed": SEED, "draws": DRAWS, "genes": len(x["gene"]),
            "components": len(set(x["component"])), "finite_pairs": int(x["n_pairs"].sum()),
            "fold_sizes": np.bincount(x["fold"]).tolist(), "max_absolute_difference": worst,
            "mean_within_gene_pearson": {}}
    for scale in SCALES:
        r = x[scale+"_pearson"]
        meta["mean_within_gene_pearson"][scale] = {
            "n_defined": int(np.isfinite(r).sum()), "mean": float(np.nanmean(r))}
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/"intervals.csv").open("w", newline="") as h:
        writer = csv.writer(h, lineterminator="\n")
        writer.writerow(["scale", "quantity", "estimate", "low", "high"])
        writer.writerows(rows)
    (args.out/"audit.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
