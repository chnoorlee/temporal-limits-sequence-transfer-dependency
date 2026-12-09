"""Run the retrospectively locked four-scale 24Q4 Ridge analysis on the S18 cohort."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn


SCALES = (("8m", "t6_8M", 320), ("35m", "t12_35M", 480),
          ("150m", "t30_150M", 640), ("650m", "t33_650M", 1280))
METHODS = [f"esm2_{size}_ridge" for size, _, _ in SCALES]
ENDPOINTS = (0, 3)


def verify(root, lock):
    for line in lock.read_text().splitlines():
        digest, name = line.split("  ", 1)
        with (root / name).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != actual:
            raise ValueError(f"Locked file mismatch: {name}")


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root, out):
    here = Path(__file__).resolve().parent
    original_lock = root / "supplemental_prott5/LOCK.sha256"
    for base, lock in [(here, here / "analysis.sha256"), (root, here / "inputs.sha256"),
                       (root, original_lock)]:
        verify(base, lock)
    sys.path[:0] = [str(root / "supplemental_baselines"), str(root / "code")]
    from family_inductive import gene_mean_metrics, gene_mean_targets
    from run_baselines import (ALPHAS, SEEDS, partitions, read_embedding, read_names,
                               ridge_config, ridge_predictions, select, sha256)
    from run_family_holdout_experiment import derive_seeded_family_assignments
    from run_family_inductive_experiment import _selection_key, _unit_embeddings
    from score_baselines import BOOTSTRAP_SEED, N_DRAWS, metrics, pair_intervals

    prior = root / "supplemental_prott5"
    old_jobs = json.loads((prior / "run_01/run.json").read_text())["jobs"]
    old_choices = {(j["seed"], j["test_fold"]): j["heads"] for j in old_jobs}
    with np.load(prior / "run_01/predictions.npz", allow_pickle=False) as archive:
        old = {name: archive[name] for name in archive.files}
    data = root / "data/processed"
    full_genes = read_names(data / "genes.txt")
    cells = read_names(data / "cell_lines.txt")
    matrix = np.load(data / "gene_effect.npy", mmap_mode="r", allow_pickle=False)
    if (len(full_genes), len(cells)) != (17768, 1103) or matrix.shape != (17768, 1103):
        raise ValueError("Unexpected 24Q4 cohort")
    with (prior / "matched/match_manifest.tsv").open() as handle:
        manifest = list(csv.DictReader(handle, delimiter="\t"))
    np.testing.assert_array_equal(full_genes, [row["gene"] for row in manifest])
    kept = np.array([row["status"] == "included" for row in manifest])
    genes = np.asarray(full_genes)[kept]
    target = gene_mean_targets(matrix, np.flatnonzero(kept))
    np.testing.assert_array_equal(genes, old["gene"])
    np.testing.assert_array_equal(SEEDS, old["seed"])
    np.testing.assert_allclose(target, old["target"], atol=1e-12, rtol=0)
    n = len(genes)
    if n != 17765 or len(np.unique(genes)) != n:
        raise ValueError("Unexpected matched genes")
    folds = np.full((3, n), -1, dtype=np.int8)
    references = np.full((3, n), np.nan)
    predictions = np.full((3, n, len(SCALES)), np.nan)
    leakage_checks = []
    for index, seed in enumerate(SEEDS):
        fold_manifest = root / "results/family_holdout_v1/identity_30/fold_manifest.tsv"
        assignments = derive_seeded_family_assignments(fold_manifest, full_genes, split_seed=seed)
        folds[index] = np.array([x.fold for x in assignments], dtype=np.int8)[kept]
        components = np.array([x.component_id for x in assignments])[kept]
        np.testing.assert_array_equal(components, old["component"])
        np.testing.assert_array_equal(folds[index], old["fold"][index])
        for k in range(5):
            train, valid, outer_train, test = partitions(folds[index], k)
            sizes = [int(mask.sum()) for mask in (train, valid, outer_train, test)]
            if min(sizes) <= 0:
                raise ValueError("Empty partition")
            inner = np.intersect1d(components[train], components[valid]).size
            outer = np.intersect1d(components[outer_train], components[test]).size
            if inner or outer:
                raise ValueError("Found overlapping sequence components")
            references[index, test] = target[outer_train].mean()
            leakage_checks.append(dict(seed=seed, fold=k, sizes=sizes,
                                       inner_overlap=inner, outer_overlap=outer))
    np.testing.assert_allclose(references, old["reference"], atol=1e-12, rtol=0)
    if np.unique(components).size != 11574:
        raise ValueError("Unexpected component count")
    traces = []
    replay = {}
    for m, (size, stem, width) in enumerate(SCALES):
        prefix = data / ("esm2_" + stem + "_residue_chunked")
        if m not in ENDPOINTS:
            artifact = json.loads(prefix.with_suffix(".manifest.json").read_text())
            for name, path in (("embeddings", prefix.with_suffix(".npy")),
                               ("names", prefix.with_suffix(".names.txt"))):
                if artifact["outputs"][name]["sha256"] != sha256(path):
                    raise ValueError("Representation differs from extraction receipt")
            if artifact["input"]["fasta"]["sha256"] != sha256(data / "gene_seqs.fa"):
                raise ValueError("Mismatched extraction FASTA")
        features = _unit_embeddings(read_embedding(prefix, full_genes, width)[kept], size)
        for i, seed in enumerate(SEEDS):
            for k in range(5):
                train, valid, outer_train, test = partitions(folds[i], k)
                grid = ridge_predictions(features, target, train, valid, ALPHAS)
                alpha, trace = select(grid, ridge_config, target[valid], target[train].mean(),
                                      gene_mean_metrics, _selection_key)
                if m in ENDPOINTS and (
                    alpha != old_choices[seed, k][METHODS[m]]["selected"]["config"]["alpha"]
                ):
                    raise ValueError(f"Endpoint penalty mismatch in {size}, seed {seed}, fold {k}")
                traces.append(dict(method=METHODS[m], seed=seed, outer_fold=k, **trace))
                predictions[i, test, m] = ridge_predictions(
                    features, target, outer_train, test, (alpha,)
                )[alpha]
            print(f"Completed {METHODS[m]} split {seed}", flush=True)
        if m in ENDPOINTS:
            original = old["prediction"][:, :, list(old["method"]).index(METHODS[m])]
            delta = float(np.max(np.abs(predictions[:, :, m] - original)))
            np.testing.assert_allclose(predictions[:, :, m], original, rtol=0, atol=1e-8)
            replay[METHODS[m]] = dict(maximum_absolute_prediction_difference=delta,
                                      matched_penalty_selections=15)
    if not all(np.isfinite(a).all() for a in (predictions, references, target)):
        raise ValueError("Nonfinite prediction or scoring input")
    verify(root, here / "inputs.sha256")
    verify(root, original_lock)
    consensus, ref = predictions.mean(axis=0), references.mean(axis=0)
    rows = []
    for i, seed in enumerate(SEEDS):
        rows.extend(dict(split=str(seed), method=model,
                         **metrics(target, predictions[i, :, m], references[i]))
                    for m, model in enumerate(METHODS))
    rows.extend(dict(split="consensus", method=model, **metrics(target, consensus[:, m], ref))
                for m, model in enumerate(METHODS))
    draws = pair_intervals((consensus[None, :, :] - target[None, :, None]) ** 2,
                           (ref[None, :] - target[None, :]) ** 2, components)[:, 0, :]
    contrasts = []
    for m in range(1, len(METHODS)):
        low, high = np.quantile(draws[:, m] - draws[:, m - 1], [0.025, 0.975])
        delta = rows[3 * len(METHODS) + m]["r2"] - rows[3 * len(METHODS) + m - 1]["r2"]
        contrasts.append(dict(larger=METHODS[m], smaller=METHODS[m - 1],
                              delta_r2=delta, ci95_lower=low, ci95_upper=high))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "scores.csv", rows)
    write_csv(out / "paired_adjacent_contrasts.csv", contrasts)
    np.savez_compressed(out / "predictions.npz", gene=genes, component=components, seed=SEEDS,
                        fold=folds, target=target, reference=references, method=METHODS,
                        prediction=predictions)
    (out / "selection.json").write_text(json.dumps(traces, indent=2, allow_nan=False) + "\n")
    receipt = dict(release="24Q4", cells=len(cells), genes=n, components=len(np.unique(components)),
                   s18_genes_components_seeds_and_folds_equal=True,
                   target_max_abs_diff=float(np.max(np.abs(target - old["target"]))),
                   reference_max_abs_diff=float(np.max(np.abs(references - old["reference"]))),
                   endpoints=replay, partition_checks=leakage_checks, bootstrap_draws=N_DRAWS,
                   bootstrap_seed=BOOTSTRAP_SEED, python=platform.python_version(),
                   numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                   original_lock_sha256=sha256(original_lock),
                   analysis_lock_sha256=sha256(here / "analysis.sha256"),
                   input_lock_sha256=sha256(here / "inputs.sha256"),
                   prediction_sha256=sha256(out / "predictions.npz"))
    (out / "verification.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
