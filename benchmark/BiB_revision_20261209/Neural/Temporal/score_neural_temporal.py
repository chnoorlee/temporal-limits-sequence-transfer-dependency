"""Score the frozen 24Q4 ProtT5 neural mean head against matched Ridge in 26Q3."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NEURAL = HERE.parent
ROOT = HERE.parents[2]
PARENT_TEMPORAL = HERE.parents[1] / "Temporal"
HISTORICAL = ROOT / "BiB_revision_20261206/Evidence"
BUNDLE = HISTORICAL / "Historical_Round4/Reproducibility_Bundle.zip"
RIDGE = HISTORICAL / "prott5/run_01/predictions.npz"
FROZEN = NEURAL / "run/oof_predictions.npz"
FROZEN_SCORE = NEURAL / "run/scores.json"
ARCHIVED_TEMPORAL = PARENT_TEMPORAL / "results_raw.json"
LOCK = HERE / "LOCK.json"
NEURAL_NAME = "prott5_decomp_mean_only"
RIDGE_NAME = "prott5_ridge"
SOURCE_ROSTERS = PARENT_TEMPORAL / "rosters"

sys.dont_write_bytecode = True
sys.path.insert(0, str(PARENT_TEMPORAL))
from score import RAW_SHA, aggregate_raw, digest, load_history, load_rosters, paired, position, summarize


def inputs(raw):
    if raw.stat().st_size != 497_139_964 or digest(raw) != RAW_SHA:
        raise ValueError("26Q3 input differs from the canonical digest")
    files = (
        HERE / "score_neural_temporal.py",
        HERE / "PROTOCOL.md",
        NEURAL / "LOCK.sha256",
        FROZEN_SCORE,
        FROZEN,
        RIDGE,
        BUNDLE,
        ARCHIVED_TEMPORAL,
        PARENT_TEMPORAL / "score.py",
        PARENT_TEMPORAL / "temporal_26q3_validation.py",
        PARENT_TEMPORAL / "freeze.json",
        *(SOURCE_ROSTERS / name for name in (
            "new_26q3_model_ids.txt",
            "temporal_183_absent_full_24q4_ids.txt",
            "temporal_75_previously_24q4_labeled_ids.txt",
        )),
    )
    return {
        "raw_name": raw.name,
        "raw_bytes": raw.stat().st_size,
        "raw_sha256": RAW_SHA,
        "local_inputs": {path.relative_to(ROOT).as_posix(): digest(path) for path in files},
    }


def audit_predictors():
    expect = json.loads(FROZEN_SCORE.read_bytes())
    if digest(FROZEN) != expect["oof_predictions_sha256"] or digest(RIDGE) != expect["archived_prott5_ridge_sha256"]:
        raise ValueError("24Q4 predictor archive checksum failed")
    if not len(expect["jobs"]) == 45 or digest(NEURAL / "LOCK.sha256") != expect["lock_sha256"]:
        raise ValueError("Unexpected neural evidence roster or lock")
    with np.load(FROZEN, allow_pickle=False) as handle:
        frozen = dict(handle)
    with np.load(RIDGE, allow_pickle=False) as handle:
        ridge = dict(handle)
    for name in ("gene", "component", "fold", "reference"):
        np.testing.assert_array_equal(frozen[name], ridge[name])
    for seeds in (frozen["split_seed"], frozen["training_seed"], ridge["seed"]):
        np.testing.assert_array_equal(seeds, [42, 43, 44])
    np.testing.assert_array_equal(
        frozen[RIDGE_NAME], ridge["prediction"][:, :, ridge["method"].tolist().index(RIDGE_NAME)],
    )
    if frozen[NEURAL_NAME].shape != (3, 3, 17765):
        raise ValueError("Incomplete 24Q4 neural OOF prediction matrix")
    return frozen


def score_panel(frozen, genes, target, comparison, campaign):
    eligible = np.isin(genes, frozen["gene"])
    genes, target = genes[eligible], target[eligible]
    rows = position(frozen["gene"], genes)
    components = frozen["component"][rows]
    np.testing.assert_array_equal(components, campaign["component_ids"][position(campaign["gene_ids"], genes)])
    ref_by_split = frozen["reference"][:, rows]
    reference = ref_by_split.mean(axis=0)
    ridge_by_split = frozen[RIDGE_NAME][:, rows]
    neural_by_pair = frozen[NEURAL_NAME][:, :, rows]
    predictions = {
        NEURAL_NAME: neural_by_pair.mean(axis=(0, 1)),
        RIDGE_NAME: ridge_by_split.mean(axis=0),
    }
    metrics = {name: summarize(pred, target, reference) for name, pred in predictions.items()}
    if genes.size != comparison["genes"] or np.unique(components).size != comparison["components"]:
        raise ValueError("Ridge-matched cohort counts differ from the frozen temporal comparison")
    expected = comparison["metrics"][RIDGE_NAME]
    for key, value in metrics[RIDGE_NAME].items():
        np.testing.assert_allclose(value, expected[key], rtol=0, atol=1e-13)
    sensitivity = []
    for i, split in enumerate(frozen["split_seed"]):
        ridge = summarize(ridge_by_split[i], target, ref_by_split[i])
        for j, seed in enumerate(frozen["training_seed"]):
            neural = summarize(neural_by_pair[i, j], target, ref_by_split[i])
            sensitivity.append({
                "split_seed": int(split), "training_seed": int(seed),
                NEURAL_NAME: neural, RIDGE_NAME: ridge, "delta_r2": (neural["r2_vs_frozen_consensus_global"] - ridge["r2_vs_frozen_consensus_global"]),
            })
    evidence = {
        "gene": genes, "component": components, "observed_mean": target,
        "reference": reference, **predictions,
    }
    return {
        "genes": int(genes.size), "components": int(np.unique(components).size),
        "ridge_same_gene_and_reference_identity": True, "metrics": metrics,
        "contrasts": paired(predictions, target, reference, components, [(NEURAL_NAME, RIDGE_NAME)]),
        "seed_sensitivity": sensitivity,
    }, evidence


def check_lock(receipt, raw):
    if receipt != inputs(raw):
        raise ValueError("Source or input differs from the frozen temporal lock")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "score"))
    parser.add_argument("--raw", required=True, type=Path)
    args = parser.parse_args()
    if args.phase == "freeze":
        receipt = inputs(args.raw)
        with LOCK.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(receipt, stream, indent=2)
            stream.write("\n")
        print(f"Frozen temporal analysis lock {digest(LOCK)}", flush=True)
        return

    receipt = json.loads(LOCK.read_bytes())
    check_lock(receipt, args.raw)
    output = HERE / "scores.json"
    if output.exists():
        raise FileExistsError(output)
    predictors = audit_predictors()
    campaign, archived = load_history(BUNDLE)
    rosters = load_rosters(SOURCE_ROSTERS)
    outcomes = aggregate_raw(args.raw, rosters, campaign["gene_ids"])
    np.testing.assert_array_equal(archived[0], outcomes[258][0])
    replay_error = float(np.max(np.abs(outcomes[258][1] - archived[1])))
    if replay_error > 1e-12:
        raise ValueError("Raw 258 outcome replay differs from the canonical archived means")
    prior = json.loads(ARCHIVED_TEMPORAL.read_bytes())
    result = {
        "scope": "subsequent retrospective DepMap 26Q3 transfer of 24Q4-only frozen OOF predictors",
        "no_26q3_fitting_selection_or_calibration": True,
        "later_release_cohorts_previously_examined_for_other_models": True,
        "lock_sha256": digest(LOCK),
        "raw_sha256": RAW_SHA,
        "replayed_258_max_gene_mean_error": replay_error,
        "frozen_24q4_oof_sha256": digest(FROZEN),
        "bootstrap": {"unit": "sequence component", "replicates": 5000, "seed": 20261029},
        "cohorts": {},
    }
    combined = {}
    for n, (genes, target) in outcomes.items():
        original = prior["cohorts"][str(n)]["matched_ridge"]
        panel, arrays = score_panel(predictors, genes, target, original, campaign)
        result["cohorts"][str(n)] = {"model_count": n, **panel}
        combined.update({f"{name}_{n}": values for name, values in arrays.items()})
    check_lock(receipt, args.raw)
    temporary = HERE / "panel_predictions.tmp.npz"
    artifact = HERE / "panel_predictions.npz"
    np.savez_compressed(temporary, **combined)
    temporary.replace(artifact)
    result["panel_predictions_sha256"] = digest(artifact)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({count: panel["metrics"] for count, panel in result["cohorts"].items()}))


if __name__ == "__main__":
    main()

