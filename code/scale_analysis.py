#!/usr/bin/env python3
"""Summarise the ESM-2 scale probe across five component-disjoint folds.

Builds per-gene out-of-fold consensus vectors for each method from the five
``*-ss42-ts42`` runs of a scale, then reports R-squared against the consensus
global reference and paired component-bootstrap intervals for
method-minus-baseline and method-minus-static-stack.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


KEYS = {
    "method": "family_distance_stack_gene_mean_prediction",
    "baseline": "job_selected_baseline_gene_mean_prediction",
    "global": "global_train_mean_prediction",
    "static_stack": "static_convex_stack_gene_mean_prediction",
    "weighted_knn": "sequence_weighted_knn_gene_mean_prediction",
    "ridge": "plm_ridge_gene_mean_prediction",
    "knn": "sequence_knn_gene_mean_prediction",
    "mean_only": "decomp_mean_only_gene_mean_prediction",
}


def _r2(prediction, target, reference):
    denominator = float(np.sum((reference - target) ** 2))
    if denominator <= 0:
        return float("nan")
    return float(1.0 - np.sum((prediction - target) ** 2) / denominator)


def _groups(components):
    grouped = {}
    for index, value in enumerate(components.tolist()):
        grouped.setdefault(value, []).append(index)
    return [np.asarray(indices, dtype=np.int64) for indices in grouped.values()]


def _bootstrap_delta(candidate, reference, global_prediction, target, components,
                     replicates=5000, seed=20261203):
    groups = _groups(components)
    global_loss = np.square(global_prediction - target)
    candidate_loss = np.square(candidate - target)
    reference_loss = np.square(reference - target)
    sums_candidate = np.asarray([np.sum((global_loss - candidate_loss)[g]) for g in groups])
    sums_delta = np.asarray([np.sum((reference_loss - candidate_loss)[g]) for g in groups])
    sums_den = np.asarray([np.sum(global_loss[g]) for g in groups])
    sizes = np.asarray([g.size for g in groups], dtype=np.int64)
    rng = np.random.default_rng(seed)
    boot_candidate = np.empty(replicates)
    boot_delta = np.empty(replicates)
    chunk = max(1, 500_000 // max(1, len(groups)))
    for start in range(0, replicates, chunk):
        stop = min(replicates, start + chunk)
        sampled = rng.integers(0, len(groups), size=(stop - start, len(groups)))
        count = np.sum(sizes[sampled], axis=1)
        den = np.sum(sums_den[sampled], axis=1)
        boot_candidate[start:stop] = np.sum(sums_candidate[sampled], axis=1) / count
        boot_delta[start:stop] = np.divide(
            np.sum(sums_delta[sampled], axis=1), den,
            out=np.full(stop - start, np.nan), where=den > 0,
        )
    alpha = 0.025
    denominator = float(np.sum(global_loss))
    return {
        "candidate_mse_gain": {
            "estimate": float(np.mean(global_loss - candidate_loss)),
            "ci_low": float(np.nanquantile(boot_candidate, alpha)),
            "ci_high": float(np.nanquantile(boot_candidate, 1 - alpha)),
        },
        "delta_r2": {
            "estimate": None if denominator <= 0 else float(np.sum(reference_loss - candidate_loss) / denominator),
            "ci_low": float(np.nanquantile(boot_delta, alpha)),
            "ci_high": float(np.nanquantile(boot_delta, 1 - alpha)),
        },
        "n_components": len(groups),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale-root", type=Path, required=True)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    run_dirs = sorted(args.scale_root.glob("*-ss42-ts42"))
    if len(run_dirs) != 5:
        raise SystemExit(f"expected five folds, found {len(run_dirs)}")

    n_genes = 0
    for run_dir in run_dirs:
        with np.load(run_dir / "predictions.npz", allow_pickle=False) as handle:
            n_genes = max(n_genes, int(handle["outer_test_gene_indices"].max()) + 1)
    arrays = {
        key: np.full(n_genes, np.nan) for key in ("method", "baseline", "global", "static_stack",
                                                  "weighted_knn", "ridge", "knn", "mean_only")
    }
    arrays["observed"] = np.full(n_genes, np.nan)
    components = np.full(n_genes, "", dtype="<U32")
    filled = np.zeros(n_genes, dtype=bool)
    for run_dir in run_dirs:
        with np.load(run_dir / "predictions.npz", allow_pickle=False) as handle:
            index = handle["outer_test_gene_indices"].astype(np.int64)
            if np.any(filled[index]):
                raise SystemExit(f"duplicate gene across folds: {run_dir.name}")
            filled[index] = True
            arrays["observed"][index] = handle["observed_gene_mean"]
            arrays["global"][index] = handle["global_train_mean_prediction"]
            components[index] = handle["outer_test_component_ids"]
            for short, key in KEYS.items():
                arrays[short][index] = handle[key]
    if not np.all(filled):
        raise SystemExit("missing genes")

    target = arrays["observed"].astype(np.float64)
    global_prediction = arrays["global"].astype(np.float64)
    finite = np.isfinite(target) & np.isfinite(global_prediction)
    components = components[finite]
    target = target[finite]
    global_prediction = global_prediction[finite]

    report = {"scale": args.scale, "n_genes": int(target.size), "methods": {}}
    for short in ("method", "baseline", "static_stack", "weighted_knn", "ridge", "knn", "mean_only"):
        values = arrays[short].astype(np.float64)[finite]
        report["methods"][short] = {
            "r2": _r2(values, target, global_prediction),
            "mse": float(np.mean((values - target) ** 2)),
        }
    report["method_minus_baseline"] = _bootstrap_delta(
        arrays["method"].astype(np.float64)[finite],
        arrays["baseline"].astype(np.float64)[finite],
        global_prediction, target, components,
    )
    report["method_minus_static"] = _bootstrap_delta(
        arrays["method"].astype(np.float64)[finite],
        arrays["static_stack"].astype(np.float64)[finite],
        global_prediction, target, components,
    )
    (args.outdir / f"scale_{args.scale}.json").write_text(
        json.dumps(report, indent=1, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({
        "scale": args.scale,
        "method": report["methods"]["method"]["r2"],
        "baseline": report["methods"]["baseline"]["r2"],
        "static": report["methods"]["static_stack"]["r2"],
        "delta_vs_baseline": report["method_minus_baseline"]["delta_r2"],
        "delta_vs_static": report["method_minus_static"]["delta_r2"],
    }, indent=1))


if __name__ == "__main__":
    main()
