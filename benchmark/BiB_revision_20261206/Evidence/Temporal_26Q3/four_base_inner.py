#!/usr/bin/env python3
"""Fair four-base stack probe: fit weights on inner validation only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

BOOTSTRAP_REPLICATES = 2000
CONSTRAINT_TOLERANCE = 1e-7
MAX_ITERATIONS = 2000
FTOL = 1e-12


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
        raise RuntimeError(f"static fit failed: {result.message}")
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
        raise RuntimeError(f"adaptive fit failed: {result.message}")
    start = np.asarray(result.x[:n_bases], dtype=np.float64)
    end = np.asarray(result.x[n_bases:], dtype=np.float64)
    if abs(np.sum(end) - 1.0) > CONSTRAINT_TOLERANCE:
        raise RuntimeError("endpoint weights do not sum to one")
    return start, end - start


def _predict_adaptive(
    bases: np.ndarray, z: np.ndarray, start: np.ndarray, slope: np.ndarray
) -> np.ndarray:
    weight = (1.0 - z[:, None]) * start + z[:, None] * (start + slope)
    return np.sum(weight * bases, axis=1)


def _r2(prediction: np.ndarray, target: np.ndarray, reference: np.ndarray) -> float:
    return 1.0 - float(np.sum(np.square(prediction - target))) / float(
        np.sum(np.square(target - reference))
    )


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
        deltas[replicate] = _r2(
            prediction_a[rows], target[rows], reference[rows]
        ) - _r2(prediction_b[rows], target[rows], reference[rows])
    return {
        "estimate": float(
            _r2(prediction_a, target, reference)
            - _r2(prediction_b, target, reference)
        ),
        "ci_low": float(np.quantile(deltas, 0.025)),
        "ci_high": float(np.quantile(deltas, 0.975)),
        "n_components": int(unique.size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dumps = sorted(args.dump_dir.glob("*.npz"))
    if len(dumps) != 5:
        raise SystemExit(f"expected 5 dumps, found {len(dumps)}")

    collected = {
        key: []
        for key in (
            "target",
            "reference",
            "component",
            "method",
            "baseline",
            "mean_only",
            "four_static",
            "four_adaptive",
            "three_static",
            "three_adaptive",
        )
    }
    for dump_path in dumps:
        with np.load(dump_path, allow_pickle=False) as payload:
            inner_bases = np.asarray(payload["inner_bases"], dtype=np.float64)
            inner_target = np.asarray(payload["inner_target"], dtype=np.float64)
            inner_z = np.asarray(payload["inner_z"], dtype=np.float64)
            outer_bases = np.asarray(payload["outer_bases"], dtype=np.float64)
            outer_target = np.asarray(payload["outer_target"], dtype=np.float64)
            outer_z = np.asarray(payload["outer_z"], dtype=np.float64)
            outer_global = np.asarray(payload["outer_global"], dtype=np.float64)
            component = np.asarray(payload["component_ids"], dtype=str)
            method = np.asarray(payload["method_prediction"], dtype=np.float64)
            baseline = np.asarray(payload["baseline_prediction"], dtype=np.float64)

        if inner_bases.shape[1] != 4 or outer_bases.shape[1] != 4:
            raise SystemExit(f"unexpected base count in {dump_path}")
        if inner_bases.shape[0] != inner_target.size:
            raise SystemExit(f"inner alignment failure in {dump_path}")
        if outer_bases.shape[0] != outer_target.size:
            raise SystemExit(f"outer alignment failure in {dump_path}")

        static_four = _fit_static(inner_bases, inner_target)
        start_four, slope_four = _fit_adaptive(
            inner_bases, inner_target, inner_z, penalty=0.01
        )
        static_three = _fit_static(inner_bases[:, :3], inner_target)
        start_three, slope_three = _fit_adaptive(
            inner_bases[:, :3], inner_target, inner_z, penalty=0.01
        )

        collected["target"].append(outer_target)
        collected["reference"].append(
            np.full(outer_target.size, float(outer_global), dtype=np.float64)
            if np.ndim(outer_global) == 0
            else np.asarray(outer_global, dtype=np.float64)
        )
        collected["component"].append(component)
        collected["method"].append(method)
        collected["baseline"].append(baseline)
        collected["mean_only"].append(outer_bases[:, 3])
        collected["four_static"].append(outer_bases @ static_four)
        collected["four_adaptive"].append(
            _predict_adaptive(outer_bases, outer_z, start_four, slope_four)
        )
        collected["three_static"].append(outer_bases[:, :3] @ static_three)
        collected["three_adaptive"].append(
            _predict_adaptive(outer_bases[:, :3], outer_z, start_three, slope_three)
        )

    data = {key: np.concatenate(values) for key, values in collected.items()}
    target = data["target"]
    reference = data["reference"]
    component = data["component"]

    methods = {
        "registered_method": data["method"],
        "selected_baseline": data["baseline"],
        "mean_only_alone": data["mean_only"],
        "three_base_static_inner_fit": data["three_static"],
        "three_base_adaptive_inner_fit": data["three_adaptive"],
        "four_base_static_inner_fit": data["four_static"],
        "four_base_adaptive_inner_fit": data["four_adaptive"],
    }
    report = {
        "n_genes": int(target.size),
        "n_components": int(np.unique(component).size),
        "fit_protocol": (
            "weights fitted on inner-validation only; four bases "
            "G/K/R/DECOMP-MEAN-ONLY; adaptive lambda=0.01; evaluated on outer test"
        ),
        "methods": {
            name: {"r2": _r2(prediction, target, reference)}
            for name, prediction in methods.items()
        },
        "deltas": {
            "four_base_static_minus_selected_baseline": _bootstrap_delta(
                data["four_static"], data["baseline"], target, reference, component, 201
            ),
            "four_base_adaptive_minus_selected_baseline": _bootstrap_delta(
                data["four_adaptive"], data["baseline"], target, reference, component, 202
            ),
            "four_base_adaptive_minus_registered_method": _bootstrap_delta(
                data["four_adaptive"], data["method"], target, reference, component, 203
            ),
            "four_base_adaptive_minus_four_base_static": _bootstrap_delta(
                data["four_adaptive"], data["four_static"], target, reference, component, 204
            ),
            "four_base_static_minus_three_base_static": _bootstrap_delta(
                data["four_static"], data["three_static"], target, reference, component, 205
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
