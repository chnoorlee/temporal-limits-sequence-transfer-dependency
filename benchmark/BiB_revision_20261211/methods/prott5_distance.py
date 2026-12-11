"""Score saved ProtT5 OOF predictions by nearest outer-training cosine distance."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def distances(unit, folds, components, block_size=256):
    """Use one matrix multiplication per query block, then exclude each test fold."""
    n_splits, n_genes = folds.shape
    out = np.empty((n_splits, n_genes))
    for assignment in folds:
        np.testing.assert_array_equal(np.unique(assignment), np.arange(5))
        for fold in range(5):
            held = assignment == fold
            if np.intersect1d(components[held], components[~held]).size:
                raise ValueError("Component present on both sides of an outer fold")
    for start in range(0, n_genes, block_size):
        stop = min(start + block_size, n_genes)
        cosine = unit[start:stop] @ unit.T
        for s, assignment in enumerate(folds):
            eligible = assignment[start:stop, None] != assignment[None, :]
            out[s, start:stop] = 1 - np.max(cosine, axis=1, where=eligible, initial=-np.inf)
    # Verify separated queries with a direct vector dot-product over eligible candidates.
    for assignment, values in zip(folds, out):
        for query in np.linspace(0, n_genes - 1, 11, dtype=int):
            train = assignment != assignment[query]
            direct = 1 - (unit[train] @ unit[query]).max()
            np.testing.assert_allclose(values[query], direct, atol=3e-14, rtol=0)
    if not np.isfinite(out).all() or out.min() < -3e-14 or out.max() > 2 + 3e-14:
        raise ValueError("Non-finite or out-of-range cosine distance")
    return np.clip(out, 0, 2)


def metrics(y, pred, reference):
    error = pred - y
    return float(np.abs(error).mean()), float(1 - (error @ error) / np.square(reference - y).sum())


def write_table(filename, columns, rows):
    with filename.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matched", type=Path, help="Matched ProtT5 input directory")
    parser.add_argument("ridge", type=Path, help="Matched 24Q4 Ridge run directory")
    parser.add_argument("mlp", type=Path, help="Matched 24Q4 neural-head run directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = {
        "matrix": args.matched / "matched_prott5.npz",
        "ridge": args.ridge / "predictions.npz",
        "mlp": args.mlp / "oof_predictions.npz",
    }
    audit = json.loads((args.matched / "match_audit.json").read_text())
    scores = json.loads((args.mlp / "scores.json").read_text())
    hashes = {name: digest(path) for name, path in paths.items()}
    expected = dict(matrix=audit["matched_matrix_sha256"], ridge=scores["archived_prott5_ridge_sha256"],
                    mlp=scores["oof_predictions_sha256"])
    if hashes != expected:
        raise ValueError("Input archives differ from the original match or neural-head receipt")
    with np.load(paths["matrix"], allow_pickle=False) as features:
        genes = features["gene"]
        matrix = features["matrix"].astype(np.float64)
    with np.load(paths["mlp"], allow_pickle=False) as nn, np.load(paths["ridge"], allow_pickle=False) as rr:
        for source in (rr, nn):
            np.testing.assert_array_equal(source["gene"], genes)
        for key in ("fold", "component", "target", "reference"):
            np.testing.assert_array_equal(rr[key], nn[key])
        np.testing.assert_array_equal(rr["seed"], [42, 43, 44])
        np.testing.assert_array_equal(nn["split_seed"], rr["seed"])
        np.testing.assert_array_equal(nn["training_seed"], [42, 43, 44])
        folds, components, target = nn["fold"], nn["component"], nn["target"]
        refs = nn["reference"]
        for s, assignment in enumerate(folds):
            for fold in range(5):
                held = assignment == fold
                np.testing.assert_allclose(refs[s, held], target[~held].mean(), rtol=0, atol=1e-12)
        reference = refs.mean(axis=0)
        ridge_idx, = np.flatnonzero(rr["method"] == "prott5_ridge")
        ridge_pred = rr["prediction"][:, :, ridge_idx]
        np.testing.assert_array_equal(ridge_pred, nn["prott5_ridge"])
        ridge_pred = ridge_pred.mean(axis=0)
        mlp_pred = nn["prott5_decomp_mean_only"].mean(axis=(0, 1))
    if matrix.shape != (17765, 1024) or np.unique(genes).size != len(genes):
        raise ValueError("Incomplete or non-unique matched roster")
    if not all(np.isfinite(x).all() for x in (target, reference, mlp_pred, ridge_pred, matrix)):
        raise ValueError("Non-finite inputs")
    norm = np.linalg.norm(matrix, axis=1)
    if (norm == 0).any():
        raise ValueError("Zero-length embedding")
    matrix /= norm[:, None]
    distance = distances(matrix, folds, components)
    means = distance.mean(axis=0)
    cuts = np.quantile(means, [0.25, 0.5, 0.75], method="linear")
    quartile = np.searchsorted(cuts, means, side="left") + 1
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for q in range(1, 5):
        selected = quartile == q
        row = [q, int(selected.sum()), means[selected].min(), means[selected].max()]
        for pred in (ridge_pred, mlp_pred):
            row.extend(metrics(target[selected], pred[selected], reference[selected]))
        rows.append(row)
    columns = ("quartile", "genes", "distance_min", "distance_max", "ridge_mae", "ridge_r2",
               "mlp_mae", "mlp_r2")
    write_table(args.output / "distance_quartiles.tsv", columns, rows)
    write_table(args.output / "distance_membership.tsv",
                ("gene", "component", "d42", "d43", "d44", "mean_distance", "quartile"),
                zip(genes, components, *distance, means, quartile))
    checks = {}
    for name, pred in (("prott5_ridge", ridge_pred), ("prott5_decomp_mean_only", mlp_pred)):
        mae, r2 = metrics(target, pred, reference)
        np.testing.assert_allclose(r2, scores["consensus"][name]["r2"], rtol=0, atol=1e-12)
        checks[name] = {"mae": mae, "r2": r2}
    summary = {
        "genes": len(genes), "components": len(np.unique(components)),
        "boundary_rule": "linear quantiles, ties in lower quartile", "boundaries": cuts.tolist(),
        "whole_roster": checks, "input_sha256": hashes, "numpy": np.__version__,
        "plan_sha256": digest(Path(__file__).with_name("distance_plan.md")),
        "script_sha256": digest(Path(__file__)),
    }
    (args.output / "distance_checks.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
