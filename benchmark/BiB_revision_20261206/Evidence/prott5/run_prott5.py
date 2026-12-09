"""Run the locked, matched-subset ProtT5 and ESM-2 component-fold comparison."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy
import sklearn


METHODS = ("dipeptide_aac_length_ridge", "esm2_8m_ridge", "esm2_650m_ridge", "prott5_ridge")


def score_predictions(path: Path) -> dict:
    from score_baselines import BOOTSTRAP_SEED, N_DRAWS, metrics, pair_intervals

    with np.load(path, allow_pickle=False) as predictions:
        genes = predictions["gene"]
        components = predictions["component"]
        seeds = predictions["seed"]
        folds = predictions["fold"]
        target = predictions["target"]
        reference = predictions["reference"]
        prediction = predictions["prediction"]
        methods = tuple(predictions["method"])
    if methods != METHODS or len(np.unique(genes)) != len(genes):
        raise ValueError("Unexpected predictors or repeated genes in prediction artifact")
    if not all(np.isfinite(array).all() for array in (target, reference, prediction)):
        raise ValueError("Incomplete held-out predictions")
    for seed_index, fold_ids in enumerate(folds):
        if set(fold_ids) != set(range(5)):
            raise ValueError("An original component fold is missing")
        for outer_fold in range(5):
            test = fold_ids == outer_fold
            if np.intersect1d(components[test], components[~test]).size:
                raise ValueError("Sequence component in training and test")
            np.testing.assert_allclose(reference[seed_index, test], target[~test].mean(),
                                       atol=1e-12, rtol=0)
    consensus = prediction.mean(axis=0)
    consensus_reference = reference.mean(axis=0)
    within_seed = {
        str(seed): {model: metrics(target, prediction[index, :, m], reference[index])
                    for m, model in enumerate(methods)}
        for index, seed in enumerate(seeds)
    }
    consensus_scores = {model: metrics(target, consensus[:, m], consensus_reference)
                        for m, model in enumerate(methods)}
    bootstrap = pair_intervals(np.square(consensus[None, :, :] - target[None, :, None]),
                               np.square(consensus_reference[None, :] - target[None, :]),
                               components)[..., 0, :]
    comparisons = {}
    for earlier, later in combinations(range(len(methods)), 2):
        left, right = methods[later], methods[earlier]
        low, high = np.quantile(bootstrap[:, later] - bootstrap[:, earlier], [0.025, 0.975])
        comparisons[f"{left}_vs_{right}"] = {
            "delta_r2": consensus_scores[left]["r2"] - consensus_scores[right]["r2"],
            "ci95_lower": float(low),
            "ci95_upper": float(high),
        }
    return {
        "genes": len(genes),
        "components": len(np.unique(components)),
        "r2_denominator": "gene-specific average of three outer-training means",
        "bootstrap": {"draws": N_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "sequence component"},
        "consensus": consensus_scores,
        "per_seed": within_seed,
        "component_feature_contrasts": comparisons,
    }


def run(root: Path, inputs: Path, out: Path) -> None:
    sys.path.insert(0, str(root / "supplemental_baselines"))
    sys.path.insert(0, str(root / "code"))
    from family_inductive import gene_mean_metrics, gene_mean_targets
    from run_baselines import (ALPHAS, SEEDS, check_lock, partitions, read_embedding,
                               read_fasta, read_names, ridge_config, ridge_predictions,
                               select, sequence_features, sha256)
    from run_family_holdout_experiment import derive_seeded_family_assignments
    from run_family_inductive_experiment import _selection_key, _unit_embeddings

    lock = inputs / "LOCK.sha256"
    check_lock(root, lock)
    data = root / "data/processed"
    genes = read_names(data / "genes.txt")
    cells = read_names(data / "cell_lines.txt")
    outcomes = np.load(data / "gene_effect.npy", mmap_mode="r", allow_pickle=False)
    if (len(genes), len(cells)) != (17_768, 1_103) or outcomes.shape != (len(genes), len(cells)):
        raise ValueError("Unexpected 24Q4 development cohort")
    matched = inputs / "matched"
    match_audit = json.loads((matched / "match_audit.json").read_text())
    if (sha256(data / "gene_seqs.fa") != match_audit["fasta_sha256"]
            or sha256(data / "genes.txt") != match_audit["gene_roster_sha256"]
            or sha256(matched / "matched_prott5.npz") != match_audit["matched_matrix_sha256"]
            or sha256(matched / "match_manifest.tsv") != match_audit["match_manifest_sha256"]):
        raise ValueError("24Q4 input differs from the exact-match receipt")
    with (matched / "match_manifest.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    selected = [row for row in rows if row["status"] == "included"]
    np.testing.assert_array_equal(genes, [row["gene"] for row in rows])
    retained = np.asarray([row["status"] == "included" for row in rows])
    with np.load(matched / "matched_prott5.npz", allow_pickle=False) as archive:
        for name in ("gene", "accession", "sequence_sha256"):
            np.testing.assert_array_equal(archive[name], [row[name] for row in selected])
        prot = archive["matrix"]
    if prot.shape != (int(retained.sum()), 1024):
        raise ValueError("Unexpected ProtT5 matrix dimensions")

    names = np.asarray(genes)[retained]
    target = gene_mean_targets(outcomes, np.flatnonzero(retained))
    _, descriptors = sequence_features(read_fasta(data / "gene_seqs.fa"), genes)
    features = {
        METHODS[0]: descriptors[retained],
        METHODS[1]: _unit_embeddings(
            read_embedding(data / "esm2_t6_8M_residue_chunked", genes, 320)[retained], "ESM-2 8M"
        ),
        METHODS[2]: _unit_embeddings(
            read_embedding(data / "esm2_t33_650M_residue_chunked", genes, 1280)[retained], "ESM-2 650M"
        ),
        METHODS[3]: _unit_embeddings(prot, "ProtT5-XL-U50"),
    }
    manifest = root / "results/family_holdout_v1/identity_30/fold_manifest.tsv"
    folds = np.full((len(SEEDS), len(names)), -1, dtype=np.int8)
    reference = np.full(folds.shape, np.nan, dtype=np.float64)
    predictions = np.full((*folds.shape, len(METHODS)), np.nan, dtype=np.float64)
    selection = []
    components = None
    for seed_idx, seed in enumerate(SEEDS):
        assignments = derive_seeded_family_assignments(manifest, genes, split_seed=seed)
        split = np.asarray([assignment.fold for assignment in assignments], dtype=np.int8)[retained]
        seeded_components = np.asarray([assignment.component_id for assignment in assignments])[retained]
        if components is None:
            components = seeded_components
        else:
            np.testing.assert_array_equal(components, seeded_components)
        folds[seed_idx] = split
        for test_fold in range(5):
            print(f"Fitting sequence component seed {seed} outer fold {test_fold}", flush=True)
            train, validation, outer_train, test = partitions(split, test_fold)
            masks = (train, validation, outer_train, test)
            if not all(mask.any() for mask in masks):
                raise ValueError("Restricting to exact matches emptied a partition")
            if np.intersect1d(components[test], components[outer_train]).size:
                raise ValueError("Outer test component overlaps training")
            if np.intersect1d(components[validation], components[train]).size:
                raise ValueError("Inner validation component overlaps training")
            inner_mean = float(target[train].mean())
            reference[seed_idx, test] = float(target[outer_train].mean())
            job = {"seed": seed, "test_fold": test_fold,
                   "partition_sizes": [int(mask.sum()) for mask in masks], "heads": {}}
            for m, (model, matrix) in enumerate(features.items()):
                candidates = ridge_predictions(matrix, target, train, validation, ALPHAS)
                alpha, job["heads"][model] = select(candidates, ridge_config, target[validation],
                                                   inner_mean, gene_mean_metrics, _selection_key)
                predicted = ridge_predictions(matrix, target, outer_train, test, (alpha,))[alpha]
                predictions[seed_idx, test, m] = predicted
            selection.append(job)

    check_lock(root, lock)
    path = out / "predictions.npz"
    np.savez_compressed(path, gene=names, component=components, seed=SEEDS, fold=folds, target=target,
                        reference=reference, method=METHODS, prediction=predictions)
    result = score_predictions(path)
    result.update({"release": "24Q4", "cell_models": len(cells), "match_audit": match_audit,
                   "prediction_sha256": sha256(path), "lock_sha256": sha256(lock)})
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    receipt = {"jobs": selection, "python": platform.python_version(), "numpy": np.__version__,
               "scipy": scipy.__version__, "scikit_learn": sklearn.__version__}
    (out / "run.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.root.resolve(), args.inputs.resolve(), args.out)

