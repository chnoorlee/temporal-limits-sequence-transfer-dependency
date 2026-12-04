#!/usr/bin/env python3
"""Post hoc four-base stack probe.

Adds the matched mean-only neural prediction (DECOMP-MEAN-ONLY) as a fourth
base predictor to the registered global/KNN/ridge stack and compares static and
distance-adaptive four-base stacks with the registered method and the nested
selected baseline.

This is an exploratory outer-cohort cross-fit, not the registered inner-
validation stack fit: weights are cross-fitted within each outer-test partition
so that no gene contributes its own label to its prediction.  It answers whether
the registered stack's disadvantage can be attributed to its base-predictor set
rather than to the distance-adaptive term.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

BOOTSTRAP_REPLICATES = 2000
CONSTRAINT_TOLERANCE = 1e-7
MAX_ITERATIONS = 2000
FTOL = 1e-12
INNER_FOLDS = 5


def _component_fold(component_id: str, seed: str, n_folds: int = INNER_FOLDS) -> int:
    digest = hashlib.sha256(f"{seed}\x00{component_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % n_folds


def _fit_static(bases: np.ndarray, target: np.ndarray) -> np.ndarray:
    n_bases = bases.shape[1]

    def objective(weights: np.ndarray) -> float:
        residual = bases @ weights - target
        return float(np.mean(np.square(residual), dtype=np.float64))

    result = minimize(
        objective,
        np.full(n_bases, 1.0 / n_bases, dtype=np.float64),
        method="SLSQP",
        bounds=[(0.0, None)] * n_bases,
        constraints=[{"type": "eq", "fun": lambda value: np.sum(value) - 1.0}],
        options={"maxiter": MAX_ITERATIONS, "ftol": FTOL, "disp": False},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"static four-base fit failed: {result.message}")
    return np.asarray(result.x, dtype=np.float64)


def _fit_adaptive(
    bases: np.ndarray, target: np.ndarray, z: np.ndarray, penalty: float
) -> tuple[np.ndarray, np.ndarray]:
    n_bases = bases.shape[1]

    def objective(parameter: np.ndarray) -> float:
        start = parameter[:n_bases]
        end = parameter[n_bases:]
        weight = (1.0 - z[:, None]) * start + z[:, None] * end
        residual = np.sum(weight * bases, axis=1) - target
        slope = end - start
        return float(
            np.mean(np.square(residual), dtype=np.float64)
            + penalty * np.sum(np.square(slope), dtype=np.float64)
        )

    constraints = [
        {"type": "eq", "fun": lambda value: np.sum(value[:n_bases]) - 1.0},
        {"type": "eq", "fun": lambda value: np.sum(value[n_bases:]) - 1.0},
        # b_global >= 0 and b_weighted_knn <= 0, matching the registered signs.
        {"type": "ineq", "fun": lambda value: value[n_bases] - value[0]},
        {"type": "ineq", "fun": lambda value: value[1] - value[n_bases + 1]},
    ]
    result = minimize(
        objective,
        np.full(2 * n_bases, 1.0 / n_bases, dtype=np.float64),
        method="SLSQP",
        bounds=[(0.0, None)] * (2 * n_bases),
        constraints=constraints,
        options={"maxiter": MAX_ITERATIONS, "ftol": FTOL, "disp": False},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"adaptive four-base fit failed: {result.message}")
    start = np.asarray(result.x[:n_bases], dtype=np.float64)
    end = np.asarray(result.x[n_bases:], dtype=np.float64)
    if abs(np.sum(end) - 1.0) > CONSTRAINT_TOLERANCE:
        raise RuntimeError("adaptive four-base endpoint weights do not sum to one")
    return start, end - start


def _predict_adaptive(
    bases: np.ndarray, z: np.ndarray, start: np.ndarray, slope: np.ndarray
) -> np.ndarray:
    weight = (1.0 - z[:, None]) * start + z[:, None] * (start + slope)
    return np.sum(weight * bases, axis=1)


def _r2(prediction: np.ndarray, target: np.ndarray, reference: np.ndarray) -> float:
    sse = float(np.sum(np.square(prediction - target)))
    denominator = float(np.sum(np.square(target - reference)))
    return 1.0 - sse / denominator


def _load_fold(run_dir: Path) -> dict[str, np.ndarray]:
    with np.load(run_dir / "predictions.npz", allow_pickle=False) as payload:
        arrays = {
            "target": np.asarray(payload["observed_gene_mean"], dtype=np.float64),
            "component": np.asarray(payload["outer_test_component_ids"], dtype=str),
            "z": np.asarray(payload["distance_gate_z"], dtype=np.float64),
            "global": np.asarray(
                payload["global_train_mean_prediction"], dtype=np.float64
            ),
            "knn": np.asarray(
                payload["sequence_weighted_knn_gene_mean_prediction"],
                dtype=np.float64,
            ),
            "ridge": np.asarray(
                payload["plm_ridge_gene_mean_prediction"], dtype=np.float64
            ),
            "mean_only": np.asarray(
                payload["decomp_mean_only_gene_mean_prediction"], dtype=np.float64
            ),
            "method": np.asarray(
                payload["family_distance_stack_gene_mean_prediction"],
                dtype=np.float64,
            ),
            "baseline": np.asarray(
                payload["job_selected_baseline_gene_mean_prediction"],
                dtype=np.float64,
            ),
        }
    return arrays


def _collect(scale_root: Path, scale: str) -> dict[str, np.ndarray]:
    run_dirs = sorted(
        path
        for path in (scale_root / f"scale_{scale}").iterdir()
        if path.is_dir() and (path / "predictions.npz").is_file()
    )
    if len(run_dirs) != 5:
        raise RuntimeError(f"expected 5 runs for {scale}, found {len(run_dirs)}")
    pieces: dict[str, list[np.ndarray]] = {
        key: []
        for key in (
            "target",
            "component",
            "z",
            "global",
            "knn",
            "ridge",
            "mean_only",
            "method",
            "baseline",
            "four_static",
            "four_adaptive",
        )
    }
    for run_dir in run_dirs:
        fold = _load_fold(run_dir)
        bases = np.column_stack(
            [fold["global"], fold["knn"], fold["ridge"], fold["mean_only"]]
        )
        target = fold["target"]
        z = fold["z"]
        component = fold["component"]
        static_prediction = np.full(target.shape, np.nan, dtype=np.float64)
        adaptive_prediction = np.full(target.shape, np.nan, dtype=np.float64)
        component_folds = np.asarray(
            [_component_fold(value, f"{scale}-{run_dir.name}") for value in component],
            dtype=np.int64,
        )
        for inner in range(INNER_FOLDS):
            held_out = component_folds == inner
            if not np.any(held_out):
                continue
            train = ~held_out
            if np.unique(component_folds[train]).size < 2:
                continue
            static_weights = _fit_static(bases[train], target[train])
            static_prediction[held_out] = bases[held_out] @ static_weights
            start, slope = _fit_adaptive(
                bases[train], target[train], z[train], penalty=0.01
            )
            adaptive_prediction[held_out] = _predict_adaptive(
                bases[held_out], z[held_out], start, slope
            )
        if not np.all(np.isfinite(static_prediction)):
            raise RuntimeError(f"incomplete static cross-fit in {run_dir}")
        if not np.all(np.isfinite(adaptive_prediction)):
            raise RuntimeError(f"incomplete adaptive cross-fit in {run_dir}")
        pieces["target"].append(target)
        pieces["component"].append(component)
        pieces["z"].append(z)
        pieces["global"].append(fold["global"])
        pieces["knn"].append(fold["knn"])
        pieces["ridge"].append(fold["ridge"])
        pieces["mean_only"].append(fold["mean_only"])
        pieces["method"].append(fold["method"])
        pieces["baseline"].append(fold["baseline"])
        pieces["four_static"].append(static_prediction)
        pieces["four_adaptive"].append(adaptive_prediction)
    return {key: np.concatenate(values) for key, values in pieces.items()}


def _bootstrap_delta(
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
    target: np.ndarray,
    reference: np.ndarray,
    component: np.ndarray,
    seed: int,
) -> dict[str, float]:
    unique = np.unique(component)
    index = {value: position for position, value in enumerate(unique)}
    component_index = np.asarray([index[value] for value in component], dtype=np.int64)
    members = [np.flatnonzero(component_index == position) for position in range(unique.size)]
    rng = np.random.default_rng(seed)
    deltas = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for replicate in range(BOOTSTRAP_REPLICATES):
        sampled = rng.integers(0, unique.size, size=unique.size)
        rows = np.concatenate([members[position] for position in sampled])
        r2_a = _r2(prediction_a[rows], target[rows], reference[rows])
        r2_b = _r2(prediction_b[rows], target[rows], reference[rows])
        deltas[replicate] = r2_a - r2_b
    estimate = _r2(prediction_a, target, reference) - _r2(
        prediction_b, target, reference
    )
    return {
        "estimate": float(estimate),
        "ci_low": float(np.quantile(deltas, 0.025)),
        "ci_high": float(np.quantile(deltas, 0.975)),
        "n_components": int(unique.size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale-root", type=Path, required=True)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data = _collect(args.scale_root, args.scale)
    target = data["target"]
    reference = data["global"]
    component = data["component"]
    methods = {
        "registered_method": data["method"],
        "selected_baseline": data["baseline"],
        "mean_only_alone": data["mean_only"],
        "four_base_static": data["four_static"],
        "four_base_adaptive": data["four_adaptive"],
    }
    report = {
        "scale": args.scale,
        "n_genes": int(target.size),
        "n_components": int(np.unique(component).size),
        "fit_protocol": (
            "outer-cohort component-disjoint cross-fit; 5 inner folds; "
            "four bases G/K/R/DECOMP-MEAN-ONLY; adaptive lambda=0.01"
        ),
        "methods": {
            name: {"r2": _r2(prediction, target, reference)}
            for name, prediction in methods.items()
        },
        "deltas": {
            "four_base_static_minus_selected_baseline": _bootstrap_delta(
                data["four_static"], data["baseline"], target, reference, component, 101
            ),
            "four_base_adaptive_minus_selected_baseline": _bootstrap_delta(
                data["four_adaptive"], data["baseline"], target, reference, component, 102
            ),
            "four_base_adaptive_minus_registered_method": _bootstrap_delta(
                data["four_adaptive"], data["method"], target, reference, component, 103
            ),
            "four_base_adaptive_minus_four_base_static": _bootstrap_delta(
                data["four_adaptive"], data["four_static"], target, reference, component, 104
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
