"""Rescore held-out predictions and form paired component-bootstrap intervals."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


N_DRAWS = 5000
BOOTSTRAP_SEED = 260206
FEATURE_CONTRASTS = (
    ("esm2_8m_ridge", "dipeptide_aac_length_ridge"),
    ("esm2_650m_ridge", "dipeptide_aac_length_ridge"),
    ("esm2_8m_plus_dipeptide_ridge", "dipeptide_aac_length_ridge"),
    ("esm2_650m_plus_dipeptide_ridge", "dipeptide_aac_length_ridge"),
    ("esm2_8m_plus_dipeptide_ridge", "esm2_8m_ridge"),
    ("esm2_650m_plus_dipeptide_ridge", "esm2_650m_ridge"),
)


def metrics(truth: np.ndarray, prediction: np.ndarray, reference: np.ndarray) -> dict:
    mse = np.mean(np.square(prediction - truth))
    reference_mse = np.mean(np.square(reference - truth))
    return {
        "n": int(truth.size),
        "r2": float(1 - mse / reference_mse),
        "mse": float(mse),
        "pearson": float(np.corrcoef(truth, prediction)[0, 1]),
    }


def pair_intervals(error: np.ndarray, reference_error: np.ndarray, component: np.ndarray):
    _, group = np.unique(component, return_inverse=True)
    n_groups = int(np.max(group) + 1)
    n_schemes, _, n_models = error.shape
    sums = np.stack(
        [np.bincount(group, weights=error[s, :, m])
         for s in range(n_schemes) for m in range(n_models)]
        + [np.bincount(group, weights=reference_error[s]) for s in range(n_schemes)],
        axis=-1,
    )
    bootstrap_r2 = np.empty((N_DRAWS, n_schemes, n_models))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for start in range(0, N_DRAWS, 32):
        stop = min(start + 32, N_DRAWS)
        sample = rng.integers(n_groups, size=(stop - start, n_groups))
        sampled_sums = sums[sample].sum(axis=1)
        losses = sampled_sums[:, :-n_schemes].reshape(-1, n_schemes, n_models)
        bootstrap_r2[start:stop] = 1 - losses / sampled_sums[:, -n_schemes:, None]
    return bootstrap_r2


def audit_rosters(data) -> None:
    symbols = data["gene"]
    components = data["component"]
    seed = data["seed"].tolist()
    scheme = data["scheme"].tolist()
    if seed != [42, 43, 44] or scheme != ["component", "random"]:
        raise ValueError("Unexpected split implementation")
    if symbols.size != 17_768 or np.unique(symbols).size != symbols.size:
        raise ValueError("Gene roster is incomplete or duplicated")
    for array_name in ("reference", "prediction", "target"):
        if not np.isfinite(data[array_name]).all():
            raise ValueError(f"Nonfinite artifact {array_name}")
    truth = data["target"]
    for seed_index in range(3):
        grouped = data["fold"][0, seed_index]
        random = data["fold"][1, seed_index]
        np.testing.assert_array_equal(np.bincount(grouped), np.bincount(random))
        for fold_ids, scheme_index in ((grouped, 0), (random, 1)):
            if set(fold_ids) != set(range(5)):
                raise ValueError("A split lacks an outer fold")
            for fold_id in range(5):
                test = fold_ids == fold_id
                outer_train = components[~test]
                expected_exposure = np.isin(components[test], np.unique(outer_train))
                if scheme_index == 0 and expected_exposure.any():
                    raise ValueError("Grouped split contains component overlap")
                np.testing.assert_array_equal(
                    data["component_exposed"][scheme_index, seed_index, test], expected_exposure
                )
                np.testing.assert_allclose(
                    data["reference"][scheme_index, seed_index, test], truth[~test].mean(),
                    atol=1e-12, rtol=0,
                )


def score(path: Path) -> dict:
    metadata = json.loads((path.parent / "run.json").read_text())
    with path.open("rb") as inp:
        if hashlib.file_digest(inp, "sha256").hexdigest() != metadata["prediction_sha256"]:
            raise ValueError("Predictions differ from the run receipt")
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    audit_rosters(data)
    targets = data["target"]
    predictions = data["prediction"]
    reference = data["reference"]
    models = data["model"].tolist()
    view = predictions.mean(axis=1)
    reference_view = reference.mean(axis=1)
    boot = pair_intervals(np.square(view - targets[None, :, None]),
                          np.square(reference_view - targets[None, :]), data["component"])

    def compare(a, b):
        sa, ma = a
        sb, mb = b
        delta = (metrics(targets, view[sa, :, ma], reference_view[sa])["r2"]
                 - metrics(targets, view[sb, :, mb], reference_view[sb])["r2"])
        draws = boot[:, sa, ma] - boot[:, sb, mb]
        low, high = np.quantile(draws, [0.025, 0.975])
        return {"delta_r2": float(delta), "ci95_lower": float(low), "ci95_upper": float(high)}

    schemes = data["scheme"].tolist()
    by_scheme = {
        scheme: {
            model: metrics(targets, view[s, :, m], reference_view[s])
            for m, model in enumerate(models)
        }
        for s, scheme in enumerate(schemes)
    }
    by_seed = {
        scheme: {
            str(seed): {
                model: metrics(targets, predictions[s, i, :, m], reference[s, i])
                for m, model in enumerate(models)
            }
            for i, seed in enumerate(data["seed"].tolist())
        }
        for s, scheme in enumerate(schemes)
    }
    exposures = data["component_exposed"]
    replay = [job["archived_replay_max_abs_difference"] for job in metadata["jobs"]
              if job["archived_replay_max_abs_difference"] is not None]
    if len(replay) != 5:
        raise ValueError("Expected all five archive checks")
    return {
        "cohort": metadata["cohort"], "components": int(np.unique(data["component"]).size),
        "r2_denominator": "gene-specific mean of three held-out outer-training references",
        "bootstrap": {"draws": N_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "sequence component"},
        "consensus": by_scheme,
        "per_seed": by_seed,
        "component_exposure_count": {
            scheme: dict(zip(map(str, data["seed"].tolist()), exposures[s].sum(axis=1).tolist(),
                             strict=True))
            for s, scheme in enumerate(schemes)
        },
        "component_exposure_incidence": {
            scheme: float(exposures[s].mean()) for s, scheme in enumerate(schemes)
        },
        "random_minus_component": {
            model: compare((1, m), (0, m)) for m, model in enumerate(models)
        },
        "component_feature_contrasts": {
            f"{a}_vs_{b}": compare((0, models.index(a)), (0, models.index(b)))
            for a, b in FEATURE_CONTRASTS
        },
        "seed_42_archived_max_abs_difference": {
            model: max(replay_result[model] for replay_result in replay) for model in replay[0]
        },
        "prediction_sha256": metadata["prediction_sha256"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    summary = score(args.run_dir / "predictions.npz")
    with (args.run_dir / "summary.json").open("x") as output:
        json.dump(summary, output, indent=2, allow_nan=False)
        output.write("\n")

