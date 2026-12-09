"""Check published scores from gene-level arrays, optionally rebuilding temporal targets."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE / "BiB_revision_20261206/Evidence"
NEW = HERE / "BiB_revision_20261209"
NEURAL = "prott5_decomp_mean_only"
RIDGE = "prott5_ridge"


def read_record(path):
    return json.loads(path.read_bytes())


def check_r2(label, target, prediction, reference, expected):
    if prediction.shape != target.shape or target.shape != reference.shape:
        raise ValueError(f"Invalid input shapes for {label}")
    denominator = np.square(reference - target).sum()
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError(f"Invalid reference for {label}")
    score = 1 - np.square(prediction - target).sum() / denominator
    np.testing.assert_allclose(score, expected, rtol=0, atol=1e-12, err_msg=label)
    print(f"{label:<55} n={target.size} R2={score:.9f}")


def check_development():
    directory = OLD / "supplemental_baselines/run_02"
    record = read_record(directory / "summary.json")["consensus"]
    with np.load(directory / "predictions.npz", allow_pickle=False) as data:
        for i, scheme in enumerate(data["scheme"]):
            reference = data["reference"][i].mean(axis=0)
            pooled = data["prediction"][i].mean(axis=0)
            for j, model in enumerate(data["model"]):
                check_r2(f"24Q4 {scheme} {model}", data["target"], pooled[:, j],
                         reference, record[scheme][model]["r2"])

    directory = NEW / "Baseline/run_02"
    record = read_record(directory / "summary.json")["consensus"]
    with np.load(directory / "predictions.npz", allow_pickle=False) as data:
        reference = data["reference"].mean(axis=0)
        pooled = data["prediction"].mean(axis=0)
        for i, model in enumerate(data["method"]):
            check_r2(f"24Q4 matched {model}", data["target"], pooled[:, i],
                     reference, record[model]["r2"])

    directory = NEW / "Neural/run"
    record = read_record(directory / "scores.json")["consensus"]
    with np.load(directory / "oof_predictions.npz", allow_pickle=False) as data:
        reference = data["reference"].mean(axis=0)
        for model, axes in ((NEURAL, (0, 1)), (RIDGE, 0)):
            check_r2(f"24Q4 matched neural comparison {model}", data["target"],
                     data[model].mean(axis=axes), reference, record[model]["r2"])


def check_temporal(raw):
    directory = NEW / "Neural/Temporal"
    cohorts = read_record(directory / "scores.json")["cohorts"]
    rebuilt = None
    if raw is not None:
        sys.path.insert(0, str(NEW / "Temporal"))
        from score import aggregate_raw, load_history, load_rosters

        campaign, archived = load_history(OLD / "Historical_Round4/Reproducibility_Bundle.zip")
        rebuilt = aggregate_raw(raw, load_rosters(NEW / "Temporal/rosters"), campaign["gene_ids"])
        np.testing.assert_array_equal(rebuilt[258][0], archived[0])
        np.testing.assert_allclose(rebuilt[258][1], archived[1], atol=1e-12, rtol=0)

    with np.load(directory / "panel_predictions.npz", allow_pickle=False) as data:
        for count, record in cohorts.items():
            genes = data[f"gene_{count}"]
            target = data[f"observed_mean_{count}"]
            if genes.size != record["genes"] or np.unique(genes).size != genes.size:
                raise ValueError(f"Gene roster mismatch for {count} models")
            if rebuilt is not None:
                all_genes, all_targets = rebuilt[int(count)]
                keep = np.isin(all_genes, genes)
                np.testing.assert_array_equal(all_genes[keep], genes)
                np.testing.assert_allclose(all_targets[keep], target, atol=1e-12, rtol=0)
            for model in (NEURAL, RIDGE):
                check_r2(f"26Q3 {count} {model}", target, data[f"{model}_{count}"],
                         data[f"reference_{count}"], record["metrics"][model]["r2_vs_frozen_consensus_global"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="official 26Q3 CRISPRGeneEffect.csv")
    arguments = parser.parse_args()
    check_development()
    check_temporal(arguments.raw)
