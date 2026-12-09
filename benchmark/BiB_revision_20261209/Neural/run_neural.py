"""Fit or score a locked retrospective ProtT5 mean-head supplement."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / "DepPLM-paper"
EVIDENCE = ROOT / "BiB_revision_20261206/Evidence"
PROTT5 = EVIDENCE / "prott5"
DATA = PAPER / "data/processed"
FOLDS = PAPER / "results/family_holdout_v1/identity_30/fold_manifest.tsv"
MATCH = PROTT5 / "matched/matched_prott5.npz"
RIDGE = PROTT5 / "run_01/predictions.npz"
LOCK = HERE / "LOCK.sha256"
SEEDS = (42, 43, 44)
METHODS = ("prott5_decomp_mean_only", "prott5_ridge")
sys.dont_write_bytecode = True
sys.path[:0] = [str(PAPER / "code"), str(EVIDENCE / "supplemental_baselines")]

from run_family_inductive_experiment import (
    EXPECTED_TRAINING_CONTRACT,
    _canonical_config,
    _expand_grid,
    _predict_decomp_mean,
    _selection_key,
    _train_decomp,
    _unit_embeddings,
    derive_seed,
    derive_seeded_family_assignments,
    gene_mean_targets,
    make_family_split,
)
from score_baselines import BOOTSTRAP_SEED, N_DRAWS, metrics, pair_intervals


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def locked_paths():
    return (
        HERE / "run_neural.py", HERE / "PROTOCOL.md",
        FOLDS, MATCH, RIDGE, PROTT5 / "matched/match_audit.json",
        PROTT5 / "matched/match_manifest.tsv", PROTT5 / "run_prott5.py",
        DATA / "gene_effect.npy", DATA / "genes.txt", DATA / "cell_lines.txt",
        DATA / "lineages.txt",
        EVIDENCE / "supplemental_baselines/score_baselines.py",
        *(PAPER / "code" / name for name in (
            "run_family_inductive_experiment.py", "run_family_holdout_experiment.py",
            "corrected_protocol.py", "family_inductive.py", "family_holdout.py",
            "run_corrected_experiments.py", "embedding_provenance.py", "models.py",
        )),
    )


def lock_text():
    return "".join(f"{sha256(path)}  {path.relative_to(ROOT).as_posix()}\n"
                   for path in locked_paths())


def check_lock():
    if LOCK.read_text(encoding="utf-8") != lock_text():
        raise ValueError("Input or source checksum differs from the frozen lock")
    return sha256(LOCK)


def names(path):
    values = path.read_text(encoding="utf-8").splitlines()
    if not values or any(not name for name in values):
        raise ValueError(f"Empty roster or roster entry at {path}")
    return np.asarray(values)


def load_cohort():
    genes = names(DATA / "genes.txt")
    cells = names(DATA / "cell_lines.txt")
    lineages = names(DATA / "lineages.txt")
    if (genes.size, cells.size, lineages.size) != (17_768, 1_103, 1_103):
        raise ValueError("Unexpected DepMap 24Q4 cohort")
    if np.unique(genes).size != genes.size or np.unique(cells).size != cells.size:
        raise ValueError("Duplicate study identifier")
    with np.load(MATCH, allow_pickle=False) as frozen:
        matched = frozen["gene"]
        embedding = frozen["matrix"]
    if embedding.shape != (17_765, 1_024) or matched.shape != (17_765,):
        raise ValueError("Unexpected exact-match embedding shape")
    retained = np.flatnonzero(np.isin(genes, matched))
    np.testing.assert_array_equal(genes[retained], matched)
    outcome = np.load(DATA / "gene_effect.npy", allow_pickle=False, mmap_mode="r")
    if outcome.shape != (genes.size, cells.size):
        raise ValueError("Gene effect matrix differs from fixed 24Q4 rosters")
    assignments = {
        seed: [all_rows[i] for i in retained]
        for seed in SEEDS
        for all_rows in [derive_seeded_family_assignments(FOLDS, genes.tolist(), split_seed=seed)]
    }
    folds = np.asarray([[row.fold for row in assignments[seed]] for seed in SEEDS])
    components = np.asarray([[row.component_id for row in assignments[seed]] for seed in SEEDS])
    with np.load(RIDGE, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["gene"], matched)
        np.testing.assert_array_equal(archive["seed"], SEEDS)
        np.testing.assert_array_equal(archive["fold"], folds)
        np.testing.assert_array_equal(components, np.broadcast_to(archive["component"], components.shape))
    return SimpleNamespace(
        genes=matched, cell_ids=cells, n_lineages=np.unique(lineages).size,
        retained=retained, outcome=outcome, assignments=assignments, folds=folds,
        components=components[0], embeddings=_unit_embeddings(embedding, "ProtT5-XL-U50").astype(np.float32),
    )


def atomic_write_json(path, record):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_fold(path, lock_sha, expected_idx, expected_genes, expected_run):
    receipt = json.loads((path / "receipt.json").read_text(encoding="utf-8"))
    archive = path / "predictions.npz"
    if (receipt["lock_sha256"] != lock_sha or receipt["predictions_sha256"] != sha256(archive)
            or tuple(receipt["job"]) != expected_run):
        raise ValueError(f"Unexpected job identity or artifact checksum in {path}")
    with np.load(archive, allow_pickle=False) as artifact:
        np.testing.assert_array_equal(artifact["index"], expected_idx)
        np.testing.assert_array_equal(artifact["gene"], expected_genes)
        prediction = artifact["prediction"]
    if prediction.shape != expected_idx.shape or not np.isfinite(prediction).all():
        raise ValueError(f"Invalid held-out predictions in {path}")
    return prediction


def fit_fold(cohort, outline, training_seed, device):
    contract = EXPECTED_TRAINING_CONTRACT
    common = {
        "patience": contract["patience"],
        "batch_size": contract["batch_size"],
        "gene_subsample": contract["gene_subsample"],
        "device": device,
        "mean_only": True,
    }
    outcome = np.full((cohort.genes.size, cohort.cell_ids.size), np.nan, dtype=cohort.outcome.dtype)
    outcome[outline.outer_train] = cohort.outcome[cohort.retained[outline.outer_train]]
    base = SimpleNamespace(
        genes=cohort.genes, cell_ids=cohort.cell_ids, gene_effect=outcome, embeddings=cohort.embeddings,
    )
    n_cells = cohort.cell_ids.size
    dimensions = SimpleNamespace(
        mutation=SimpleNamespace(matrix=SimpleNamespace(shape=(n_cells, contract["top_mut"]))),
        expression=SimpleNamespace(shape=(n_cells, contract["n_expr_pc"])),
        lineage=SimpleNamespace(shape=(n_cells, cohort.n_lineages)),
    )
    candidates = []
    for grid_index, config in enumerate(_expand_grid(contract["decomposition_grid"])):
        seed = derive_seed(training_seed, "inner-decomp", grid_index, _canonical_config(config))
        model, trace = _train_decomp(
            base, dimensions, outline.inner_train, outline.inner_validation,
            config=config, epochs=contract["inner_max_epochs"], seed=seed, **common,
        )
        del model
        candidates.append({
            "config": config, "epoch": trace["selected_epoch"], "grid_index": grid_index,
            "validation_metrics": trace["validation_metrics"], "training": trace,
        })
    selected = min(candidates, key=_selection_key)
    model, refit = _train_decomp(
        base, dimensions, outline.outer_train, None, config=selected["config"],
        epochs=selected["epoch"], seed=derive_seed(training_seed, "outer-decomp-refit"),
        force_full_epochs=True, **common,
    )
    return _predict_decomp_mean(model, outline.outer_test, device=device), {
        "parameter_initialization_dimensions": {"mutations": contract["top_mut"],
                                                "expression": contract["n_expr_pc"],
                                                "lineages": int(cohort.n_lineages)},
        "candidates": candidates, "selected_grid_index": selected["grid_index"], "refit": refit,
        "partition_sizes": {
            name: int(getattr(outline, name).size)
            for name in ("inner_train", "inner_validation", "outer_train", "outer_test")
        },
    }


def fold_job(cohort, split_seed, training_seed, outer_fold, out, lock_sha, torch):
    outline = make_family_split(cohort.assignments[split_seed], outer_fold)
    for training, heldout in (
        (outline.inner_train, outline.inner_validation), (outline.outer_train, outline.outer_test),
    ):
        if not training.size or not heldout.size:
            raise ValueError("Empty fold after exact-match restriction")
        if np.intersect1d(cohort.components[training], cohort.components[heldout]).size:
            raise ValueError("Sequence component crosses a train/holdout boundary")
    run = (split_seed, training_seed, outer_fold)
    path = out / "jobs" / f"ss{split_seed}-ts{training_seed}-of{outer_fold}"
    query_genes = cohort.genes[outline.outer_test]
    if (path / "receipt.json").is_file():
        read_fold(path, lock_sha, outline.outer_test, query_genes, run)
        print(f"Verified existing job {run}", flush=True)
        return
    path.mkdir(parents=True, exist_ok=True)
    print(f"Fitting job {run}", flush=True)
    prediction, details = fit_fold(cohort, outline, training_seed, "cuda:0")
    np.savez_compressed(
        path / "predictions.tmp.npz", index=outline.outer_test, gene=query_genes, prediction=prediction,
    )
    archive = path / "predictions.npz"
    (path / "predictions.tmp.npz").replace(archive)
    atomic_write_json(path / "receipt.json", {
        "lock_sha256": lock_sha, "predictions_sha256": sha256(archive), "job": run,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
        },
        **details,
    })
    print(f"Finished job {run}", flush=True)


def score(cohort, out, lock_sha, training_seeds, *, fallback):
    prediction = np.full((len(SEEDS), len(training_seeds), cohort.genes.size), np.nan)
    job_records = []
    for split_index, split_seed in enumerate(SEEDS):
        for train_index, train_seed in enumerate(training_seeds):
            for outer_fold in range(5):
                path = out / "jobs" / f"ss{split_seed}-ts{train_seed}-of{outer_fold}"
                idx = np.flatnonzero(cohort.folds[split_index] == outer_fold)
                prediction[split_index, train_index, idx] = read_fold(
                    path, lock_sha, idx, cohort.genes[idx], (split_seed, train_seed, outer_fold),
                )
                job_records.append({"job": path.name, "receipt_sha256": sha256(path / "receipt.json")})
    if not np.isfinite(prediction).all():
        raise ValueError("Incomplete OOF prediction cube")
    target = gene_mean_targets(cohort.outcome, cohort.retained)
    with np.load(RIDGE, allow_pickle=False) as archive:
        np.testing.assert_array_equal(target, archive["target"])
        ridge_column = archive["method"].tolist().index(METHODS[1])
        ridge = archive["prediction"][:, :, ridge_column]
        reference = archive["reference"]
    for i, folds in enumerate(cohort.folds):
        for outer_fold in range(5):
            test = folds == outer_fold
            np.testing.assert_allclose(reference[i, test], target[~test].mean(), rtol=0, atol=1e-14)
    pooled_prediction = np.stack((prediction.mean(axis=(0, 1)), ridge.mean(axis=0)), axis=-1)
    pooled_reference = reference.mean(axis=0)
    scores = {method: metrics(target, pooled_prediction[:, m], pooled_reference)
              for m, method in enumerate(METHODS)}
    boot = pair_intervals(np.square(pooled_prediction[None, :, :] - target[None, :, None]),
                          np.square(pooled_reference[None, :] - target[None, :]), cohort.components)
    contrast = boot[:, 0, 0] - boot[:, 0, 1]
    intervals = np.quantile(boot[:, 0, :], [0.025, 0.975], axis=0)
    sensitivity = []
    for i, split_seed in enumerate(SEEDS):
        ridge_score = metrics(target, ridge[i], reference[i])
        for j, training_seed in enumerate(training_seeds):
            neural_score = metrics(target, prediction[i, j], reference[i])
            sensitivity.append({
                "split_seed": split_seed, "training_seed": training_seed,
                METHODS[0]: neural_score, METHODS[1]: ridge_score,
                "delta_r2": neural_score["r2"] - ridge_score["r2"],
            })
    label = "_seed42" if fallback else ""
    archive = out / f"oof_predictions{label}.npz"
    np.savez_compressed(
        archive, gene=cohort.genes, component=cohort.components, split_seed=SEEDS,
        training_seed=training_seeds, fold=cohort.folds, target=target, reference=reference,
        prott5_decomp_mean_only=prediction, prott5_ridge=ridge,
    )
    atomic_write_json(out / f"scores{label}.json", {
        "lock_sha256": lock_sha, "oof_predictions_sha256": sha256(archive),
        "archived_prott5_ridge_sha256": sha256(RIDGE), "jobs": job_records,
        "n_components": int(np.unique(cohort.components).size), "n_genes": int(target.size),
        "n_models": int(cohort.cell_ids.size), "split_seeds": SEEDS, "training_seeds": training_seeds,
        "consensus": scores, "consensus_r2_95_interval": {
            method: intervals[:, m].tolist() for m, method in enumerate(METHODS)
        },
        "paired_delta_r2": scores[METHODS[0]]["r2"] - scores[METHODS[1]]["r2"],
        "paired_delta_r2_95_interval": np.quantile(contrast, [0.025, 0.975]).tolist(),
        "component_bootstrap_draws": N_DRAWS, "component_bootstrap_seed": BOOTSTRAP_SEED,
        "seed_sensitivity": sensitivity,
    })
    print(json.dumps(scores), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "verify", "fit", "score"))
    parser.add_argument("--seed42-only", action="store_true", help="complete 15-job fallback")
    args = parser.parse_args()
    if args.phase == "freeze":
        with LOCK.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(lock_text())
        print(f"Frozen lock {sha256(LOCK)}")
        return
    lock_sha = check_lock()
    cohort = load_cohort()
    training_seeds = SEEDS[:1] if args.seed42_only else SEEDS
    out = HERE / "run"
    if args.phase == "fit":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("The locked run requires CUDA")
        for train_seed in training_seeds:
            for split_seed in SEEDS:
                for outer_fold in range(5):
                    fold_job(cohort, split_seed, train_seed, outer_fold, out, lock_sha, torch)
    elif args.phase == "score":
        score(cohort, out, lock_sha, training_seeds, fallback=args.seed42_only)
    else:
        print(f"Lock {lock_sha} and {cohort.genes.size} matched genes verified", flush=True)
    check_lock()


if __name__ == "__main__":
    main()

