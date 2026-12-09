"""Reconstruct archived 24Q4 predictions and evaluate the locked 26Q3 extension."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import zipfile

import numpy as np
import scipy

from four_base_inner import _fit_adaptive, _fit_static, _predict_adaptive
from temporal_26q3_validation import (
    align_temporal_cohort,
    parse_gene_headers,
    regression_metrics,
    select_new_models,
)

SCALES = ("t6", "t33")
VARIANTS = (
    "registered_method",
    "mean_only_alone",
    "four_base_static_inner_fit",
    "four_base_adaptive_inner_fit",
)
CONTRASTS = {
    "650m_four_static_minus_mean_only": (
        "t33_four_base_static_inner_fit", "t33_mean_only_alone"
    ),
    "650m_minus_8m_mean_only": ("t33_mean_only_alone", "t6_mean_only_alone"),
    "8m_four_static_minus_mean_only": (
        "t6_four_base_static_inner_fit", "t6_mean_only_alone"
    ),
    "650m_four_adaptive_minus_static": (
        "t33_four_base_adaptive_inner_fit", "t33_four_base_static_inner_fit"
    ),
    "8m_four_adaptive_minus_static": (
        "t6_four_base_adaptive_inner_fit", "t6_four_base_static_inner_fit"
    ),
}
MODEL_NAMES = tuple(f"{scale}_{variant}" for scale in SCALES for variant in VARIANTS)
PROTOCOL_SHA = "462b635728ba5463903256c34454ba2cf10d0b3129d5f9199d84cf97785f7938"
OUTCOME_SHA = "31578b0fbe85d03b0c5af39120b4924c94f030fce63eb5cc918247fe21f22f00"
RAW_26Q3_SHA = "1e0c492944a7297c0eda179081a1e81a1cfe41a97628facd7eddbdda1a7504ee"
NEW_MODELS_SHA = "f6cbf7ea0f713a5b7328e1eea5c022132e043e255b4ff6a6ab126de5ae593b01"
OLD_MODELS_SHA = "a70121fdaf136915e4e82e781fc25959477c220499a455f5c235f9574a2b7683"
DEV_N = (17_768, 11_577)
TEMPORAL_N = (258, 17_070, 11_434)
BOOTSTRAP_REPLICATES = 5_000
BOOTSTRAP_SEED = 20261029


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def file_record(path: Path) -> dict:
    return {"sha256": digest(path), "bytes": path.stat().st_size}


def write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def versions() -> dict:
    return {
        "host": platform.node(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_fold(probe: Path, scale: str, fold: int) -> tuple[dict, dict]:
    run_id = f"fourbase-{scale}-of{fold}-ss42-ts42"
    run_dir = probe / f"scale_{scale}" / run_id / run_id
    dump_path = probe / f"dumps_{scale}" / f"{run_id}.npz"
    prediction_path = run_dir / "predictions.npz"
    completion_path = run_dir / "completion.json"
    manifest_path = run_dir / "run-manifest.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(completion["status"] == "complete", f"incomplete run: {run_id}")
    arguments = manifest["arguments"]
    expected = {
        "run_id": run_id, "outer_fold": fold, "identity_percent": 30,
        "split_seed": 42, "training_seed": 42, "pilot": False,
    }
    require(all(arguments[key] == val for key, val in expected.items()), f"unexpected run: {run_id}")
    artifacts = {
        path.name: file_record(path)
        for path in (dump_path, prediction_path, completion_path, manifest_path)
    }
    for path, tag in ((prediction_path, "predictions"), (manifest_path, "run_manifest")):
        record = completion["artifacts"][tag]
        require(
            all(record[key] == value for key, value in artifacts[path.name].items()),
            f"hash or byte count mismatch: {path}",
        )
    with np.load(dump_path, allow_pickle=False) as dump, np.load(
        prediction_path, allow_pickle=False
    ) as prediction:
        comparisons = {
            "component_ids": "outer_test_component_ids",
            "outer_target": "observed_gene_mean",
            "outer_z": "distance_gate_z",
            "method_prediction": "family_distance_stack_gene_mean_prediction",
            "baseline_prediction": "job_selected_baseline_gene_mean_prediction",
            "baseline_name": "job_selected_baseline_name",
        }
        for dump_key, prediction_key in comparisons.items():
            require(
                np.array_equal(dump[dump_key], prediction[prediction_key]),
                f"position-wise mismatch: {run_id}: {dump_key}",
            )
        bases = np.column_stack([
            prediction["global_train_mean_prediction"],
            prediction["sequence_weighted_knn_gene_mean_prediction"],
            prediction["plm_ridge_gene_mean_prediction"],
            prediction["decomp_mean_only_gene_mean_prediction"],
        ])
        reference = np.full(bases.shape[0], float(dump["outer_global"]))
        require(np.array_equal(bases, dump["outer_bases"]), f"base alignment failed: {run_id}")
        require(np.array_equal(reference, bases[:, 0]), f"reference mismatch: {run_id}")
        require(
            dump["baseline_name"].tolist() == ["DECOMP-MEAN-ONLY"]
            and np.array_equal(dump["baseline_prediction"], bases[:, 3]),
            f"neural mean baseline mismatch: {run_id}",
        )
        inner_bases, inner_y, inner_z = dump["inner_bases"], dump["inner_target"], dump["inner_z"]
        require(
            inner_bases.shape == (inner_y.size, 4) and inner_z.shape == inner_y.shape
            and all(np.isfinite(values).all() for values in (inner_bases, inner_y, inner_z, bases)),
            f"invalid fitted bases: {run_id}",
        )
        static = _fit_static(inner_bases, inner_y)
        start, slope = _fit_adaptive(inner_bases, inner_y, inner_z, penalty=0.01)
        for weights in (static, start, start + slope):
            require(
                np.min(weights) >= -1e-7 and abs(float(weights.sum()) - 1) < 1e-7,
                f"invalid fitted mixture: {run_id}",
            )
        require(
            slope[0] >= -1e-7 and slope[1] <= 1e-7,
            f"invalid distance-slope signs: {run_id}",
        )
        rows = {
            "gene": prediction["outer_test_gene_ids"],
            "canonical_index": prediction["outer_test_gene_indices"],
            "component": prediction["outer_test_component_ids"],
            "reference": reference,
            "target_24q4": dump["outer_target"],
            "fold": np.full(bases.shape[0], fold, dtype=np.int64),
            "registered_method": dump["method_prediction"],
            "mean_only_alone": bases[:, 3],
            "four_base_static_inner_fit": bases @ static,
            "four_base_adaptive_inner_fit": _predict_adaptive(bases, dump["outer_z"], start, slope),
        }
    receipt = {
        "run_id": run_id,
        "arguments": arguments,
        "artifacts": artifacts,
        "static_weights": static.tolist(),
        "adaptive_near_weights": start.tolist(),
        "adaptive_far_weights": (start + slope).tolist(),
    }
    return rows, receipt


def prepare(probe: Path, historical: Path, output: Path) -> None:
    require(digest(output / "PROTOCOL.md") == PROTOCOL_SHA, "protocol changed")
    retained: dict[str, np.ndarray] = {}
    provenance: dict = {"environment": versions(), "scale": {}}
    for scale in SCALES:
        jobs = [load_fold(probe, scale, fold) for fold in range(5)]
        indices = np.concatenate([rows["canonical_index"] for rows, _ in jobs])
        order = np.argsort(indices)
        merged = {
            key: np.concatenate([rows[key] for rows, _ in jobs])[order]
            for key in jobs[0][0]
        }
        require(np.array_equal(merged["canonical_index"], np.arange(DEV_N[0])), "invalid gene indices")
        require(np.unique(merged["gene"]).size == DEV_N[0], "invalid development gene roster")
        require(np.unique(merged["component"]).size == DEV_N[1], "invalid component count")
        assignment = set(zip(merged["component"].tolist(), merged["fold"].tolist(), strict=True))
        require(len(assignment) == DEV_N[1], "a sequence component crosses outer folds")
        ref_report = historical / f"inner_{scale}.json"
        historical_metrics = json.loads(ref_report.read_text(encoding="utf-8"))["methods"]
        checks = {}
        for variant in VARIANTS:
            metric = regression_metrics(
                merged[variant], merged["target_24q4"], merged["reference"]
            )["r2_vs_frozen_consensus_global"]
            expected = historical_metrics[variant]["r2"]
            require(abs(metric - expected) < 1e-8, f"development replay mismatch: {scale} {variant}")
            checks[variant] = {"replayed_r2": metric, "historical_r2": expected}
            retained[f"{scale}_{variant}"] = merged[variant]
        for key in ("gene", "canonical_index", "component", "fold", "reference"):
            if scale == SCALES[0]:
                retained[key] = merged[key]
            else:
                require(np.array_equal(retained[key], merged[key]), f"across-scale mismatch: {key}")
        provenance["scale"][scale] = {
            "historical_metrics_source": file_record(ref_report),
            "development_checks": checks,
            "jobs": [receipt for _, receipt in jobs],
        }
    with (output / "predictions_24q4.npz").open("xb") as handle:
        np.savez_compressed(handle, **retained)
    write_json(output / "preparation_receipt.json", provenance)


def freeze(output: Path) -> None:
    require(digest(output / "PROTOCOL.md") == PROTOCOL_SHA, "protocol changed")
    require(digest(output / "new_26q3_model_ids.txt") == NEW_MODELS_SHA, "cohort roster changed")
    names = (
        "PROTOCOL.md", "supplement_temporal.py", "four_base_inner.py", "temporal_26q3_validation.py",
        "new_26q3_model_ids.txt", "predictions_24q4.npz", "preparation_receipt.json",
    )
    records = {name: file_record(output / name) for name in names}
    write_json(output / "freeze_receipt.json", {
        "scope": "retrospective_same_platform_26q3_extension_only",
        "freeze_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": records,
        "expected_outcome_sha256": OUTCOME_SHA,
        "expected_raw_26q3_sha256": RAW_26Q3_SHA,
        "intervention": "no 26Q3 fitting, recalibration, or model selection",
    })


def component_bootstrap(
    predictions: np.ndarray, target: np.ndarray, reference: np.ndarray, components: np.ndarray
) -> dict:
    unique, reverse = np.unique(components, return_inverse=True)
    name_to_column = {name: index for index, name in enumerate(MODEL_NAMES)}
    error = np.square(predictions - target[:, None])
    denom = np.bincount(reverse, weights=np.square(reference - target))
    pairs = tuple(CONTRASTS.values())
    numerator = np.column_stack([
        np.bincount(reverse, weights=error[:, name_to_column[b]] - error[:, name_to_column[a]])
        for a, b in pairs
    ])
    if np.sum(denom) <= 0:
        raise ValueError("zero total reference sum of squares")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = np.empty((BOOTSTRAP_REPLICATES, len(pairs)))
    for begin in range(0, BOOTSTRAP_REPLICATES, 64):
        end = min(begin + 64, BOOTSTRAP_REPLICATES)
        indices = rng.integers(0, unique.size, size=(end - begin, unique.size))
        sampled_denom = denom[indices].sum(axis=1)
        require(np.all(sampled_denom > 0), "a bootstrap draw has zero reference error")
        boot[begin:end] = numerator[indices].sum(axis=1) / sampled_denom[:, None]
    low, high = np.quantile(boot, [0.025, 0.975], axis=0)
    points = numerator.sum(axis=0) / denom.sum()
    return {
        key: {
            "first": pair[0], "second": pair[1],
            "delta_r2": float(points[i]), "ci_low": float(low[i]), "ci_high": float(high[i]),
        }
        for i, (key, pair) in enumerate(CONTRASTS.items())
    }


def read_derived_outcomes(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    require(digest(path) == OUTCOME_SHA, "archived outcome digest mismatches release manifest")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    gene = np.asarray([row["gene"] for row in rows], dtype=str)
    component = np.asarray([row["component_id"] for row in rows], dtype=str)
    target = np.asarray([float(row["observed_mean"]) for row in rows])
    require(np.unique(gene).size == gene.size == TEMPORAL_N[1], "invalid eligible gene roster")
    require(np.unique(component).size == TEMPORAL_N[2], "invalid eligible component count")
    require(np.isfinite(target).all(), "nonfinite derived temporal outcomes")
    return gene, component, target


def check_raw(
    raw: Path, old_models: Path, new_models: list[str], rows: dict, gene: np.ndarray, target: np.ndarray
) -> dict:
    import pandas as pd

    require(digest(raw) == RAW_26Q3_SHA, "raw 26Q3 checksum mismatch")
    require(digest(old_models) == OLD_MODELS_SHA, "24Q4 model roster checksum mismatch")
    frame = pd.read_csv(raw, index_col=0, low_memory=False)
    require(frame.shape == (1361, 18434), "unexpected matrix dimensions")
    symbols, _, positions = parse_gene_headers(list(frame.columns), r"^(?P<symbol>.+?) \((?P<entrez>\d+)\)$")
    model_ids, new_positions = select_new_models(
        list(frame.index), old_models.read_text(encoding="utf-8").splitlines(), minimum_new_models=100
    )
    require(set(model_ids.tolist()) == set(new_models), "raw model IDs mismatch archived cohort")
    values = frame.to_numpy(dtype=np.float32, copy=False)[np.ix_(new_positions, positions)]
    realigned = align_temporal_cohort(
        outcome_model_by_gene=values.astype(np.float64),
        outcome_gene_symbols=symbols,
        new_model_ids=model_ids,
        consensus_gene_ids=rows["gene"],
        consensus_canonical_gene_indices=rows["canonical_index"],
        consensus_component_ids=rows["component"],
        primary_prediction=rows["t33_four_base_static_inner_fit"],
        selected_baseline_prediction=rows["t33_mean_only_alone"],
        global_prediction=rows["reference"],
        minimum_finite_fraction=0.8,
        minimum_eligible_genes=5000,
    )
    require(np.array_equal(realigned.gene_ids, gene), "raw eligible genes mismatch derivative")
    max_diff = float(np.max(np.abs(realigned.observed_gene_mean - target)))
    require(max_diff < 1e-12, "raw-derived temporal labels mismatch")
    return {"raw_matrix": file_record(raw), "maximum_target_difference": max_diff}


def score(
    output: Path, outcome: Path, raw: Path | None, old_models: Path | None, bundle: Path | None
) -> None:
    frozen_path = output / "freeze_receipt.json"
    freeze_receipt = json.loads(frozen_path.read_text(encoding="utf-8"))
    for name, record in freeze_receipt["artifacts"].items():
        require(file_record(output / name) == record, f"frozen asset changed: {name}")
    require(digest(output / "PROTOCOL.md") == PROTOCOL_SHA, "protocol changed")
    new_models = (output / "new_26q3_model_ids.txt").read_text(encoding="utf-8").splitlines()
    require(len(new_models) == len(set(new_models)) == TEMPORAL_N[0], "invalid new model roster")
    if bundle is not None:
        with zipfile.ZipFile(bundle) as archive:
            exact = [name for name in archive.namelist() if name.endswith(
                "results/diagnostics/temporal_gene_residuals.tsv"
            )]
            require(len(exact) == 1, "unexpected outcome member count")
            zipped_sha = hashlib.sha256(archive.read(exact[0])).hexdigest()
            require(zipped_sha == OUTCOME_SHA, "round 4 bundle outcome differs from manifest")
    gene, components, target = read_derived_outcomes(outcome)
    with np.load(output / "predictions_24q4.npz", allow_pickle=False) as predictions:
        rows = {key: predictions[key] for key in predictions.files}
    gene_positions = {val: i for i, val in enumerate(rows["gene"])}
    ordered = np.asarray([gene_positions[name] for name in gene], dtype=np.int64)
    require(np.array_equal(rows["component"][ordered], components), "incorrect component join")
    reference = rows["reference"][ordered]
    matrix = np.column_stack([rows[name][ordered] for name in MODEL_NAMES])
    metrics = {
        name: regression_metrics(matrix[:, j], target, reference)
        for j, name in enumerate(MODEL_NAMES)
    }
    contrasts = component_bootstrap(matrix, target, reference, components)
    for report in contrasts.values():
        first_metric = metrics[report["first"]]["r2_vs_frozen_consensus_global"]
        second_metric = metrics[report["second"]]["r2_vs_frozen_consensus_global"]
        require(abs((first_metric - second_metric) - report["delta_r2"]) < 1e-12, "inconsistent point contrast")
    require((raw is None) == (old_models is None), "raw matrix validation requires a 24Q4 roster")
    raw_report = (
        None if raw is None else check_raw(raw, old_models, new_models, rows, gene, target)
    )
    result = {
        "status": "retrospective_supplement_complete",
        "scored_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "same platform, previously accessed 26Q3 outcome, no post-release refit",
        "environment": versions(),
        "freeze_receipt": file_record(frozen_path),
        "cohort": {"new_models": TEMPORAL_N[0], "genes": gene.size, "components": TEMPORAL_N[2]},
        "outcome_derivative": file_record(outcome),
        "round4_bundle_outcome_verified": bundle is not None,
        "raw_source_direct_crosscheck": raw_report,
        "bootstrap": {
            "unit": "30_percent_identity_sequence_component",
            "replicates": BOOTSTRAP_REPLICATES, "confidence": 0.95, "seed": BOOTSTRAP_SEED,
        },
        "reference": "common matched-seed 24Q4 fold-training global mean per gene",
        "metrics": metrics,
        "contrasts": contrasts,
    }
    write_json(output / "metrics_26q3.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("--probe", type=Path, required=True)
    prep.add_argument("--historical", type=Path, required=True)
    modes.add_parser("freeze")
    evaluator = modes.add_parser("score")
    evaluator.add_argument("--outcome", type=Path, required=True)
    evaluator.add_argument("--raw", type=Path)
    evaluator.add_argument("--old-models", type=Path)
    evaluator.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.probe, args.historical, args.out)
    elif args.mode == "freeze":
        freeze(args.out)
    else:
        score(args.out, args.outcome, args.raw, args.old_models, args.bundle)


if __name__ == "__main__":
    main()
