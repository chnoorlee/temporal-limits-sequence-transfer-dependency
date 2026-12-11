"""Register the 24Q4 predictions, then replay their retrospective 26Q3 transfer."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
HEADS = HERE.parent
ROOT = HERE.parents[2]
S21 = ROOT / "BiB_revision_20261209/Neural"
EXACT = HEADS / "esm650/oof_predictions.npz"
REGISTRATION = HERE / "predictions_lock.json"
PANEL = S21 / "Temporal/panel_predictions.npz"
PRIOR_SCORES = S21 / "Temporal/scores.json"
SEEDS = (42, 43, 44)
PANELS = {258: 17067, 183: 17489}
ARRAY_SHA = "adc4df757c00b97cf09f65dee39918a6d7b30d8a84adff50782958090637f717"
INPUT_SHA = "54e7b8b627219c52c0d0d9ab7876bacb3639757873f430ef9f177314563e6eb7"
PANEL_SHA = "28afa753e81959195126fd32cb9e50cbed536c229fa9cfc4282c00f530ec1702"
PRIOR_SHA = "52176ca7e5b0386baca68b6d263c5ad60138d8256f18752ae6edc6dfe33e262e"
PROTT5_SHA = "82b3829ef3ddffd3d06c4cd76cd6bb240659468f2428c7216e0b4e5267140556"
PROTOCOL_SHA = "ff29feacb0a5b4853451e5b396dbc39120c444670961977cf331615493105d09"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path: Path, expected: str) -> None:
    if sha(path) != expected:
        raise ValueError(f"Unexpected digest for {path.name}")


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def register(embedding: Path) -> None:
    """Verify only development data and seal predictions before temporal outcome access."""
    verify(HERE / "PROTOCOL.md", PROTOCOL_SHA)
    verify(HEADS / "inputs.json", INPUT_SHA)
    verify(embedding, ARRAY_SHA)
    verify(S21 / "run/oof_predictions.npz", PROTT5_SHA)
    receipts = []
    with np.load(EXACT, allow_pickle=False) as exp, np.load(
        S21 / "run/oof_predictions.npz", allow_pickle=False
    ) as s21:
        for key in (
            "gene",
            "component",
            "fold",
            "reference",
            "target",
            "split_seed",
            "training_seed",
        ):
            np.testing.assert_array_equal(exp[key], s21[key])
        for key in ("split_seed", "training_seed"):
            np.testing.assert_array_equal(exp[key], SEEDS)
        np.testing.assert_array_equal(exp["prott5"], s21["prott5_decomp_mean_only"])
        gene, folds, cube = exp["gene"], exp["fold"], exp["esm650"]
        if cube.shape != (3, 3, 17765) or not np.isfinite(cube).all():
            raise ValueError("Incomplete exact 24Q4 prediction cube")
        for i, split in enumerate(SEEDS):
            np.testing.assert_array_equal(np.unique(folds[i]), np.arange(5))
            for j, training in enumerate(SEEDS):
                for fold in range(5):
                    job = EXACT.parent / f"ss{split}-ts{training}-of{fold}"
                    receipt = json.loads((job / "receipt.json").read_bytes())
                    if (
                        receipt["job"] != [split, training, fold]
                        or receipt["model"] != "esm650"
                        or receipt["scheme"] != "component"
                        or receipt["lock_sha256"] != INPUT_SHA
                    ):
                        raise ValueError(f"Unexpected fit {job.name}")
                    vector = job / "predictions.npz"
                    verify(vector, receipt["predictions_sha256"])
                    mask = folds[i] == fold
                    with np.load(vector, allow_pickle=False) as fit:
                        np.testing.assert_array_equal(
                            fit["index"], np.flatnonzero(mask)
                        )
                        np.testing.assert_array_equal(fit["gene"], gene[mask])
                        np.testing.assert_array_equal(
                            fit["prediction"], cube[i, j, mask]
                        )
                    receipts.append(
                        {
                            "job": job.name,
                            "receipt": sha(job / "receipt.json"),
                            "predictions": receipt["predictions_sha256"],
                        }
                    )
    write_json(
        REGISTRATION,
        {
            "protocol": PROTOCOL_SHA,
            "scoring_source": sha(Path(__file__)),
            "development_lock": INPUT_SHA,
            "esm650_residue_chunked": ARRAY_SHA,
            "prott5_oof": PROTT5_SHA,
            "matched_24q4_oof": sha(EXACT),
            "jobs": receipts,
            "s21_panel": PANEL_SHA,
            "s21_scores": PRIOR_SHA,
        },
    )


def metrics(target: np.ndarray, prediction: np.ndarray, reference: np.ndarray) -> dict:
    if not all(np.isfinite(x).all() for x in (target, prediction, reference)):
        raise ValueError("A scored vector contains a nonfinite value")
    return {
        "r2": float(
            1 - np.sum((prediction - target) ** 2) / np.sum((reference - target) ** 2)
        ),
        "mse": float(np.mean((prediction - target) ** 2)),
        "pearson": float(np.corrcoef(prediction, target)[0, 1]),
        "spearman": float(spearmanr(prediction, target).statistic),
    }


def interval(
    target: np.ndarray,
    esm: np.ndarray,
    prot: np.ndarray,
    reference: np.ndarray,
    components: np.ndarray,
) -> list:
    groups, which = np.unique(components, return_inverse=True)
    gain = np.bincount(which, weights=(esm - target) ** 2 - (prot - target) ** 2)
    denom = np.bincount(which, weights=(reference - target) ** 2)
    rng = np.random.default_rng(20261029)
    draws = np.empty(5000)
    for i in range(len(draws)):
        sampled = rng.integers(len(groups), size=len(groups))
        total = denom[sampled].sum()
        if total <= 0:
            raise ValueError("Invalid bootstrap reference denominator")
        draws[i] = gain[sampled].sum() / total
    return np.quantile(draws, [0.025, 0.975]).tolist()


def score() -> dict:
    lock = json.loads(REGISTRATION.read_bytes())
    verify(HERE / "PROTOCOL.md", PROTOCOL_SHA)
    verify(Path(__file__), lock["scoring_source"])
    verify(EXACT, lock["matched_24q4_oof"])
    if len(lock["jobs"]) != 45 or lock["esm650_residue_chunked"] != ARRAY_SHA:
        raise ValueError("Incomplete development prediction registration")
    verify(PANEL, PANEL_SHA)
    verify(PRIOR_SCORES, PRIOR_SHA)
    prior = json.loads(PRIOR_SCORES.read_bytes())["cohorts"]
    results = {
        "registration_sha256": sha(REGISTRATION),
        "replicates": 5000,
        "seed": 20261029,
        "panels": {},
    }
    with np.load(EXACT, allow_pickle=False) as fixed, np.load(
        PANEL, allow_pickle=False
    ) as panels:
        positions = {gene: i for i, gene in enumerate(fixed["gene"])}
        for n, count in PANELS.items():
            gene = panels[f"gene_{n}"]
            target = panels[f"observed_mean_{n}"]
            ix = np.array([positions[g] for g in gene])
            components = fixed["component"][ix]
            np.testing.assert_array_equal(fixed["gene"][ix], gene)
            np.testing.assert_array_equal(components, panels[f"component_{n}"])
            if len(target) != count or len(np.unique(gene)) != count:
                raise ValueError(f"Unexpected S21 panel roster for {n}")
            refs = fixed["reference"][:, ix]
            ref = refs.mean(axis=0)
            np.testing.assert_array_equal(ref, panels[f"reference_{n}"])
            cubes = {key: fixed[key][:, :, ix] for key in ("esm650", "prott5")}
            predictions = {key: v.mean(axis=(0, 1)) for key, v in cubes.items()}
            np.testing.assert_array_equal(
                predictions["prott5"], panels[f"prott5_decomp_mean_only_{n}"]
            )
            pooled = {
                key: metrics(target, value, ref) for key, value in predictions.items()
            }
            archived = prior[str(n)]["metrics"]["prott5_decomp_mean_only"]
            for key, value in pooled["prott5"].items():
                field = "r2_vs_frozen_consensus_global" if key == "r2" else key
                np.testing.assert_allclose(value, archived[field], rtol=0, atol=1e-13)
            results["panels"][str(n)] = {
                "n_genes": count,
                "n_components": int(np.unique(components).size),
                "metrics": pooled,
                "delta_prott5_minus_esm650": pooled["prott5"]["r2"]
                - pooled["esm650"]["r2"],
                "paired_ci95": interval(
                    target,
                    predictions["esm650"],
                    predictions["prott5"],
                    ref,
                    components,
                ),
                "per_seed": [
                    {
                        "split_seed": s,
                        "training_seed": t,
                        **{
                            key: metrics(target, v[i, j], refs[i])
                            for key, v in cubes.items()
                        },
                    }
                    for i, s in enumerate(SEEDS)
                    for j, t in enumerate(SEEDS)
                ],
            }
    return results


def check_replay(actual, expected) -> None:
    """Allow platform rounding only in computed floating-point measurements."""
    if isinstance(actual, dict):
        np.testing.assert_equal(set(actual), set(expected))
        for key, value in actual.items():
            check_replay(value, expected[key])
    elif isinstance(actual, list):
        np.testing.assert_equal(len(actual), len(expected))
        for left, right in zip(actual, expected, strict=True):
            check_replay(left, right)
    elif isinstance(actual, float):
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    else:
        np.testing.assert_equal(actual, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "score", "replay"))
    parser.add_argument(
        "--embedding",
        type=Path,
        default=ROOT / "DepPLM-paper/data/processed/esm2_t33_650M_residue_chunked.npy",
        help="Original ESM-2 residue-chunked embedding, used only by register",
    )
    args = parser.parse_args()
    phase = args.phase
    if phase == "register":
        register(args.embedding)
    else:
        scores = score()
        output = HERE / "scores.json"
        if phase == "score":
            write_json(output, scores)
        else:
            check_replay(scores, json.loads(output.read_bytes()))
        print(
            {
                n: (v["metrics"], v["delta_prott5_minus_esm650"], v["paired_ci95"])
                for n, v in scores["panels"].items()
            }
        )
