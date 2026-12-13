"""Validate the original single-seed fits and reduce them to gene-level statistics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SCALES = ("t6", "t12", "t30", "t33")
PREDICTIONS = {
    "method": "family_distance_stack_gene_mean_prediction",
    "baseline": "job_selected_baseline_gene_mean_prediction",
    "static_stack": "static_convex_stack_gene_mean_prediction",
    "weighted_knn": "sequence_weighted_knn_gene_mean_prediction",
    "ridge": "plm_ridge_gene_mean_prediction",
    "knn": "sequence_knn_gene_mean_prediction",
    "mean_only": "decomp_mean_only_gene_mean_prediction",
}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def residual_stats(data, cells, genes):
    obs = data["observed_gene_effect"].astype(float)
    require(obs.shape == (cells, genes) and not np.isinf(obs).any(), "bad target matrix")
    mu = np.nanmean(obs, axis=0)
    np.testing.assert_allclose(mu, data["observed_gene_mean"], atol=1e-12, rtol=0)
    y = data["observed_gene_centered_residual"].astype(float)
    np.testing.assert_array_equal(y, (obs - mu).astype(np.float32))
    pred = data["family_inductive_decomp_centered_residual_prediction"].astype(float)
    require(pred.shape == obs.shape and np.isfinite(pred).all(), "bad predicted residual")
    valid = np.isfinite(y)
    n = valid.sum(axis=0)
    require((n >= 2).all(), "insufficient pairs")
    error = np.where(valid, pred - y, 0)
    a = np.where(valid, y - np.nanmean(y, axis=0), 0)
    b = np.where(valid, pred - np.sum(np.where(valid, pred, 0), axis=0) / n, 0)
    norm = np.sqrt((a*a).sum(axis=0) * (b*b).sum(axis=0))
    corr = np.divide((a*b).sum(axis=0), norm, where=norm > 0, out=np.full(genes, np.nan))
    return {"n_pairs": n, "truth_ss": np.nansum(y*y, axis=0),
            "error_ss": (error*error).sum(axis=0), "pearson": corr}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fits", type=Path, help="Original diagnostic_scales directory")
    p.add_argument("repo", type=Path, help="Benchmark Git checkout with the manifests directory")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    m = args.repo / "manifests"
    genes = np.array((m / "genes.txt").read_text().splitlines())
    cells = np.array((m / "cell_lines.txt").read_text().splitlines())
    with (m / "identity_30/fold_manifest.tsv").open() as h:
        rows = list(csv.DictReader(h, delimiter="\t"))
    np.testing.assert_array_equal(genes, [row["gene"] for row in rows])
    comps = np.array([row["component_id"] for row in rows])
    folds = np.array([int(row["fold"]) for row in rows])
    require(len(set(genes)) == len(genes) == 17768 and len(set(cells)) == len(cells) == 1103, "roster")
    require(len(set(comps)) == len(set(zip(comps, folds))) == 11577, "component leakage")
    require(set(folds) == set(range(5)), "fold roster")
    output = {"gene": genes, "component": comps, "fold": folds}
    receipts, obs_hashes = [], {}
    common = {"target", "train_mean", "n_pairs", "truth_ss"}
    for scale in SCALES:
        for fold in range(5):
            name = f"diagnostic-scale-{scale}-of{fold}-ss42-ts42"
            run = args.fits / f"scale_{scale}" / name
            spec = json.loads((run / "completion.json").read_text())["artifacts"]["predictions"]
            path = run / "predictions.npz"
            sha = digest(path)
            require(sha == spec["sha256"] and path.stat().st_size == spec["bytes"], name)
            with np.load(path, allow_pickle=False) as data:
                idx = data["outer_test_gene_indices"]
                require(np.issubdtype(idx.dtype, np.integer), "index type")
                np.testing.assert_array_equal(np.sort(idx), np.flatnonzero(folds == fold))
                np.testing.assert_array_equal(genes[idx], data["outer_test_gene_ids"])
                np.testing.assert_array_equal(comps[idx], data["outer_test_component_ids"])
                np.testing.assert_array_equal(cells, data["cell_ids"])
                selected = data["job_selected_baseline_name"].item()
                require(selected == "DECOMP-MEAN-ONLY", "unexpected comparator")
                part = {k: data[v] for k, v in PREDICTIONS.items()}
                np.testing.assert_array_equal(part["baseline"], part["mean_only"])
                part.update(target=data["observed_gene_mean"],
                            train_mean=data["global_train_mean_prediction"])
                part.update(residual_stats(data, len(cells), len(idx)))
                obs_hash = hashlib.sha256(data["observed_gene_effect"].tobytes()).hexdigest()
                require(obs_hashes.setdefault(fold, obs_hash) == obs_hash, "different observations")
                for k, v in part.items():
                    require(v.shape == idx.shape and (k == "pearson" or np.isfinite(v).all()), k)
                    key = k if k in common else f"{scale}_{k}"
                    if k in common and scale != SCALES[0]:
                        np.testing.assert_array_equal(output[k][idx], v)
                    else:
                        if key not in output:
                            output[key] = np.empty(genes.size, dtype=v.dtype)
                        output[key][idx] = v
                receipts.append([name, idx.size, selected, sha, digest(run / "completion.json")])
    for fold in range(5):
        np.testing.assert_allclose(output["train_mean"][folds == fold],
                                   output["target"][folds != fold].mean(), rtol=0, atol=1e-12)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "scale_oof.npz", **output)
    with (args.out / "inputs.csv").open("w", newline="") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(["run", "genes", "selected", "predictions_sha256", "completion_sha256"])
        w.writerows(receipts)
    print(len(receipts), "verified archives,", genes.size, "genes,", output["n_pairs"].sum(), "pairs")


if __name__ == "__main__":
    main()
