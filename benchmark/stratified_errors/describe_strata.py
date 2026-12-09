"""Descriptive 24Q4 out-of-fold errors. Run with the v1.4.0-benchmark directory."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


def scores(target, reference, prediction):
    values = np.stack((target, reference, prediction))
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Invalid target, reference or prediction vector")
    baseline_sse = np.square(target - reference).sum()
    if baseline_sse <= 0:
        raise ValueError("Undefined stratum R2")
    error = prediction - target
    return 1 - np.square(error).sum() / baseline_sse, np.abs(error).mean()


def pfam_counts(path, expected_genes):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    np.testing.assert_array_equal([row["gene"] for row in rows], expected_genes)
    counts = []
    for row in rows:
        ids = row["pfam_ids"].split(";") if row["pfam_ids"] else []
        if len(set(ids)) != len(ids) or any(not re.fullmatch(r"PF[0-9]{5}", x) for x in ids):
            raise ValueError(f"Malformed Pfam identifiers for {row['gene']}")
        counts.append(len(ids))
    return np.array(counts)


def describe(base):
    old = base / "BiB_revision_20261206/Evidence"
    new = base / "BiB_revision_20261209"
    four_base = old / "Temporal_26Q3"
    neural_path = new / "Neural/run"
    with (np.load(old / "supplemental_baselines/run_02/predictions.npz") as original,
          np.load(four_base / "predictions_24q4.npz") as stack,
          np.load(neural_path / "oof_predictions.npz") as neural):
        for key in ("gene", "component"):
            np.testing.assert_array_equal(original[key], stack[key])
        np.testing.assert_array_equal(original["scheme"], ["component", "random"])
        for labels in (original["seed"], neural["split_seed"], neural["training_seed"]):
            np.testing.assert_array_equal(labels, [42, 43, 44])
        np.testing.assert_array_equal(original["fold"][0, 0], stack["fold"])
        np.testing.assert_array_equal(original["reference"][0, 0], stack["reference"])
        genes = original["gene"]
        matched = np.isin(genes, neural["gene"])
        if np.unique(genes).size != genes.size or genes.size != 17768 or matched.sum() != 17765:
            raise ValueError("Unexpected development roster")
        for key in ("gene", "component", "target"):
            np.testing.assert_array_equal(original[key][matched], neural[key])
        np.testing.assert_array_equal(original["fold"][0][:, matched], neural["fold"])
        target = neural["target"]
        component = neural["component"]
        neural_reference = neural["reference"].mean(axis=0)
        comparisons = {
            "ProtT5_neural_minus_ridge": (
                neural["prott5_decomp_mean_only"].mean(axis=(0, 1)),
                neural["prott5_ridge"].mean(axis=0), neural_reference),
        }
        expected = json.loads((neural_path / "scores.json").read_bytes())["consensus"]
        for pred, key in zip(comparisons["ProtT5_neural_minus_ridge"][:2],
                             ("prott5_decomp_mean_only", "prott5_ridge")):
            np.testing.assert_allclose(scores(target, neural_reference, pred)[0],
                                       expected[key]["r2"], rtol=0, atol=1e-12)
        for scale, label in (("t6", "8M"), ("t33", "650M")):
            metrics = json.loads((four_base / f"inner_{scale}.json").read_bytes())["methods"]
            predictions = []
            for method in ("four_base_adaptive_inner_fit", "four_base_static_inner_fit"):
                pred = stack[f"{scale}_{method}"]
                np.testing.assert_allclose(scores(original["target"], stack["reference"], pred)[0],
                                           metrics[method]["r2"], rtol=0, atol=1e-12)
                predictions.append(pred[matched])
            comparisons[f"ESM2_{label}_adaptive_minus_static"] = (
                predictions[0], predictions[1], stack["reference"][matched])

        component_sizes = Counter(original["component"])
        size = np.array([component_sizes[c] for c in component])
        counts = pfam_counts(new / "Baseline/run_02/pfam_manifest.tsv", neural["gene"])
        strata = {
            "all": {"all": np.ones(len(target), dtype=bool)},
            "distinct_Pfam_IDs": {"0": counts == 0, "1": counts == 1,
                                  "2": counts == 2, "3+": counts >= 3},
            "full_roster_component_size": {"1": size == 1, "2-5": (size >= 2) & (size <= 5),
                                           "6+": size >= 6},
        }
        rows = []
        for group, masks in strata.items():
            np.testing.assert_array_equal(np.sum(list(masks.values()), axis=0),
                                          np.ones(len(target), dtype=int))
            for category, mask in masks.items():
                for comparison, (first, second, reference) in comparisons.items():
                    first_r2, first_mae = scores(target[mask], reference[mask], first[mask])
                    second_r2, second_mae = scores(target[mask], reference[mask], second[mask])
                    rows.append(dict(group=group, category=category, comparison=comparison,
                                     genes=int(mask.sum()), components=len(set(component[mask])),
                                     r2_first=first_r2, r2_second=second_r2,
                                     delta_r2=first_r2-second_r2,
                                     mae_first=first_mae, mae_second=second_mae))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="Released benchmark/ directory")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("strata_24q4.csv"))
    args = parser.parse_args()
    result = describe(args.benchmark)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=result[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
