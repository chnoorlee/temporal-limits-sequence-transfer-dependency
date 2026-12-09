"""Run the locked, matched 24Q4 sequence-baseline experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import StandardScaler


SEEDS = (42, 43, 44)
ALPHAS = (0.1, 1.0, 10.0, 100.0)
UNIFORM = (5, 20, 50)
NEIGHBORS = (5, 20, 50)
TEMPERATURES = (0.03, 0.1, 0.3)
SCHEMES = ("component", "random")
ARCHIVE_KEYS = {
    "esm2_8m_ridge": "plm_ridge_gene_mean_prediction",
    "esm2_8m_weighted_knn": "sequence_weighted_knn_gene_mean_prediction",
}
METHODS = (
    "aac_length_ridge", "dipeptide_aac_length_ridge",
    "esm2_8m_ridge", "esm2_8m_weighted_knn", "esm2_650m_ridge",
    "esm2_8m_plus_dipeptide_ridge", "esm2_650m_plus_dipeptide_ridge",
)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_lock(root: Path, lock: Path) -> None:
    for line in lock.read_text().splitlines():
        expected, name = line.split("  ", 1)
        if sha256(root / name) != expected:
            raise ValueError(f"Run input differs from the pre-run lock: {name}")


def read_names(path: Path) -> list[str]:
    names = path.read_text(encoding="utf-8").splitlines()
    if any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError(f"Nonunique or blank names in {path}")
    return names


def read_fasta(path: Path) -> dict[str, str]:
    records = {}
    symbol = None
    chunks = []
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith(">"):
            if symbol is not None:
                records[symbol] = "".join(chunks).upper()
            symbol = line[1:].split("|", 1)[0]
            if symbol in records:
                raise ValueError(f"Duplicate gene FASTA record: {symbol}")
            chunks = []
        elif line.strip():
            if symbol is None:
                raise ValueError("FASTA sequence precedes its header")
            chunks.append(line.strip())
    if symbol is not None:
        records[symbol] = "".join(chunks).upper()
    if any(not sequence for sequence in records.values()):
        raise ValueError("A FASTA sequence is empty")
    return records


def sequence_features(fasta: dict[str, str], genes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    alphabet = b"ACDEFGHIKLMNPQRSTVWY"
    lookup = np.full(256, -1, dtype=np.int16)
    lookup[np.frombuffer(alphabet, dtype=np.uint8)] = np.arange(len(alphabet))
    base = np.empty((len(genes), 21), dtype=np.float64)
    dipeptides = np.empty((len(genes), 400), dtype=np.float64)
    if set(genes) != set(fasta):
        raise ValueError(f"FASTA/roster mismatch: {len(set(genes) - set(fasta))} missing and "
                         f"{len(set(fasta) - set(genes))} extra genes")
    for index, gene in enumerate(genes):
        sequence = fasta[gene].encode("ascii")
        codes = lookup[np.frombuffer(sequence, dtype=np.uint8)]
        residues = codes[codes >= 0]
        base[index, :20] = np.bincount(residues, minlength=20) / max(residues.size, 1)
        base[index, 20] = np.log1p(len(codes))
        keep_pair = (codes[:-1] >= 0) & (codes[1:] >= 0)
        pairs = codes[:-1][keep_pair] * 20 + codes[1:][keep_pair]
        dipeptides[index] = np.bincount(pairs, minlength=400) / max(pairs.size, 1)
    return base, np.column_stack((base, dipeptides))


def read_embedding(prefix: Path, genes: list[str], width: int) -> np.ndarray:
    if read_names(prefix.with_suffix(".names.txt")) != genes:
        raise ValueError(f"Embedding gene order differs: {prefix}")
    values = np.load(prefix.with_suffix(".npy"), mmap_mode="r", allow_pickle=False)
    if values.shape != (len(genes), width) or not np.isfinite(values).all():
        raise ValueError(f"Invalid embedding shape or values: {prefix}")
    return values


def random_folds(original: np.ndarray, seed: int) -> np.ndarray:
    permuted = np.random.default_rng(seed).permutation(original.size)
    random = np.empty_like(original)
    random[permuted] = np.repeat(np.arange(5), np.bincount(original, minlength=5))
    return random


def partitions(fold_ids: np.ndarray, test_fold: int) -> tuple[np.ndarray, ...]:
    test = fold_ids == test_fold
    validation = fold_ids == (test_fold + 1) % 5
    return ~(test | validation), validation, ~test, test


def ridge_predictions(
    matrix: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    query: np.ndarray,
    alphas: tuple[float, ...],
) -> dict[float, np.ndarray]:
    scaler = StandardScaler()
    training_matrix = scaler.fit_transform(matrix[train])
    query_matrix = scaler.transform(matrix[query])
    target = y[train]
    target_mean = float(target.mean())
    gram = training_matrix.T @ training_matrix
    diagonal = np.diag_indices_from(gram)
    rhs = training_matrix.T @ (target - target_mean)
    predictions = {}
    for alpha in alphas:
        penalized_gram = gram.copy()
        penalized_gram[diagonal] += alpha
        coefficients = cho_solve(cho_factor(penalized_gram, check_finite=False), rhs,
                                 check_finite=False)
        predictions[alpha] = target_mean + query_matrix @ coefficients
    return predictions


def ridge_config(alpha: float) -> dict[str, float]:
    return {"alpha": alpha}


def knn_config(parameter: tuple[int, float]) -> dict[str, int | float]:
    return {"neighbors": parameter[0], "temperature": parameter[1]}


def select(grid, config, truth: np.ndarray, reference: float, metric, key):
    entries = {
        parameter: {
            "config": config(parameter),
            "validation_metrics": metric(prediction, truth, reference),
        }
        for parameter, prediction in grid.items()
    }
    choice = min(entries, key=lambda parameter: key(entries[parameter]))
    return choice, {"selected": entries[choice], "candidates": list(entries.values())}


def verify_archived_fold(
    root: Path,
    fold: int,
    symbols: np.ndarray,
    components: np.ndarray,
    truth: np.ndarray,
    reference: float,
    out: dict[str, np.ndarray],
) -> dict[str, float]:
    archive = (root / "results/diagnostic_scales/scale_t6" /
               f"diagnostic-scale-t6-of{fold}-ss42-ts42/predictions.npz")
    with np.load(archive, allow_pickle=False) as prior:
        np.testing.assert_array_equal(symbols, prior["outer_test_gene_ids"])
        np.testing.assert_array_equal(components, prior["outer_test_component_ids"])
        np.testing.assert_allclose(truth, prior["observed_gene_mean"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(reference, prior["global_train_mean_prediction"],
                                   rtol=0, atol=1e-12)
        differences = {}
        for model, archive_key in ARCHIVE_KEYS.items():
            baseline = prior[archive_key]
            if np.max(np.abs(out[model] - baseline)) > 1e-4:
                raise ValueError(f"Material archived {model} difference in fold {fold}")
            differences[model] = float(np.max(np.abs(out[model] - baseline)))
    return differences


def run(root: Path, out: Path, lock: Path) -> None:
    check_lock(root, lock)
    sys.path.insert(0, str(root / "code"))
    from family_inductive import gene_mean_metrics, gene_mean_targets
    from run_family_holdout_experiment import derive_seeded_family_assignments
    from run_family_inductive_experiment import (
        _selection_key,
        _sequence_prediction_grid,
        _unit_embeddings,
    )

    data = root / "data/processed"
    genes = read_names(data / "genes.txt")
    symbols = np.asarray(genes)
    cells = read_names(data / "cell_lines.txt")
    outcomes = np.load(data / "gene_effect.npy", mmap_mode="r", allow_pickle=False)
    if (len(genes), len(cells)) != (17_768, 1_103) or outcomes.shape != (len(genes), len(cells)):
        raise ValueError(f"Unexpected cohort: {len(genes)} genes and {len(cells)} cells.")
    y = gene_mean_targets(outcomes, np.arange(len(genes)))
    aac, dipeptides = sequence_features(read_fasta(data / "gene_seqs.fa"), genes)
    emb8 = read_embedding(data / "esm2_t6_8M_residue_chunked", genes, 320)
    emb650 = read_embedding(data / "esm2_t33_650M_residue_chunked", genes, 1280)
    normalized8 = _unit_embeddings(emb8, "ESM-2 8M")
    normalized650 = _unit_embeddings(emb650, "ESM-2 650M")
    features = {
        "aac_length_ridge": aac,
        "dipeptide_aac_length_ridge": dipeptides,
        "esm2_650m_ridge": normalized650,
        "esm2_8m_plus_dipeptide_ridge": np.column_stack((normalized8, dipeptides)),
        "esm2_650m_plus_dipeptide_ridge": np.column_stack((normalized650, dipeptides)),
    }
    manifest = root / "results/family_holdout_v1/identity_30/fold_manifest.tsv"
    splits = np.full((len(SCHEMES), len(SEEDS), len(genes)), -1, dtype=np.int8)
    exposed = np.zeros(splits.shape, dtype=bool)
    reference = np.full(splits.shape, np.nan, dtype=np.float64)
    predictions = np.full((*splits.shape, len(METHODS)), np.nan, dtype=np.float64)
    jobs = []
    components = None
    for seed_index, seed in enumerate(SEEDS):
        assignments = derive_seeded_family_assignments(manifest, genes, split_seed=seed)
        seeded_components = np.asarray([assignment.component_id for assignment in assignments])
        if components is None:
            components = seeded_components
        else:
            np.testing.assert_array_equal(components, seeded_components)
        grouped_ids = np.asarray([assignment.fold for assignment in assignments], dtype=np.int8)
        for scheme_index, (scheme, fold_ids) in enumerate(
            zip(SCHEMES, (grouped_ids, random_folds(grouped_ids, seed)), strict=True)
        ):
            splits[scheme_index, seed_index] = fold_ids
            for test_fold in range(5):
                print(f"Fitting {scheme} seed {seed} test fold {test_fold}", flush=True)
                inner_train, validation, outer_train, test = partitions(fold_ids, test_fold)
                train_y = y[inner_train]
                inner_mean = float(train_y.mean())
                outer_mean = float(y[outer_train].mean())
                reference[scheme_index, seed_index, test] = outer_mean
                test_exposure = np.isin(components[test], np.unique(components[outer_train]))
                if scheme == "component" and test_exposure.any():
                    raise ValueError("Grouped split exposes held-out sequence components")
                exposed[scheme_index, seed_index, test] = test_exposure
                validation_grid = _sequence_prediction_grid(
                    emb8[inner_train], train_y, emb8[validation],
                    uniform_neighbors=UNIFORM, weighted_neighbors=NEIGHBORS,
                    temperatures=TEMPERATURES, ridge_alphas=ALPHAS,
                )

                def select_for_fold(candidates, config):
                    return select(candidates, config, y[validation], inner_mean,
                                  gene_mean_metrics, _selection_key)

                alpha8, ridge_trace = select_for_fold(validation_grid["ridge"], ridge_config)
                knn, knn_trace = select_for_fold(validation_grid["weighted_knn"], knn_config)
                selected = {
                    "esm2_8m_ridge": ridge_trace,
                    "esm2_8m_weighted_knn": knn_trace,
                }
                query_grid = _sequence_prediction_grid(
                    emb8[outer_train], y[outer_train], emb8[test],
                    uniform_neighbors=(knn[0],), weighted_neighbors=(knn[0],),
                    temperatures=(knn[1],), ridge_alphas=(alpha8,),
                )
                output = {
                    "esm2_8m_ridge": query_grid["ridge"][alpha8],
                    "esm2_8m_weighted_knn": query_grid["weighted_knn"][knn],
                }
                for method, matrix in features.items():
                    candidates = ridge_predictions(matrix, y, inner_train, validation, ALPHAS)
                    alpha, selected[method] = select_for_fold(candidates, ridge_config)
                    output[method] = ridge_predictions(matrix, y, outer_train, test, (alpha,))[alpha]
                if scheme == "component" and seed == SEEDS[0]:
                    replay = verify_archived_fold(root, test_fold, symbols[test], components[test],
                                                  y[test], outer_mean, output)
                else:
                    replay = None
                for method_index, method in enumerate(METHODS):
                    predictions[scheme_index, seed_index, test, method_index] = output[method]
                jobs.append({
                    "scheme": scheme, "split_seed": seed, "outer_test_fold": test_fold,
                    "partition_sizes": [int(mask.sum()) for mask in
                                        (inner_train, validation, outer_train, test)],
                    "test_component_exposure": int(test_exposure.sum()),
                    "inner_model_selection": selected, "archived_replay_max_abs_difference": replay,
                })

    if (np.any(splits < 0) or not np.isfinite(reference).all()
            or not np.isfinite(predictions).all()):
        raise ValueError("Held-out prediction arrays are incomplete")
    check_lock(root, lock)
    np.savez_compressed(
        out / "predictions.npz", gene=symbols, component=components, target=y,
        seed=np.asarray(SEEDS), scheme=np.asarray(SCHEMES), model=np.asarray(METHODS),
        fold=splits, reference=reference, component_exposed=exposed, prediction=predictions,
    )
    metadata = {
        "cohort": {"release": "24Q4", "genes": len(genes), "models": len(cells)},
        "components": len(np.unique(components)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "input_lock_sha256": sha256(lock), "prediction_sha256": sha256(out / "predictions.npz"),
        "jobs": jobs,
    }
    (out / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.root.resolve(), args.out, args.lock)

