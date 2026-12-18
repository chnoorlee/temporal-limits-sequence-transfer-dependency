"""Export component sums for independent replay of all archived ridge CIs."""
import json

import numpy as np

from fit import HERE, SCHEMES, SEEDS, load_data, require, sha, verify
from full import FULL, MODELS as LEGACY_MODELS, get_inputs
from score import panels, predictions, write_csv


def check_exposure(d, roster):
    results = []
    for scheme, folds in zip(SCHEMES, d["fold"], strict=True):
        for seed, ids in zip(SEEDS, folds, strict=True):
            count = 0
            for fold in range(5):
                test = ids == fold
                c = d["component"]
                count += int(np.isin(c[test], c[~test]).sum())
            if scheme == "component":
                require(count == 0, "leakage in component holdout")
            results.append(dict(roster=roster, scheme=scheme, seed=seed, n=len(ids),
                                exposed=count, fraction=count/len(ids)))
    return results


def totals(panel, component, y, p, reference):
    groups, group = np.unique(component, return_inverse=True)
    result = {panel + "__size": np.bincount(group)}
    for (scheme, method), predictions in p.items():
        key = f"{panel}__{scheme}__{method}"
        e = (predictions-y)**2
        # Accumulate in a different order than score_baselines.pair_intervals.
        result[key] = np.zeros(len(groups), dtype=np.float64)
        np.add.at(result[key], group[::-1], e[::-1])
    for scheme, ref in reference.items():
        result[f"{panel}__{scheme}__ref"] = np.bincount(group, weights=(ref-y)**2)
    return result


def legacy_sums():
    with np.load(FULL) as archive:
        d = dict(archive)
    p = {}
    for model in LEGACY_MODELS:
        new = []
        for k in range(3):
            path = HERE / f"full_{model}_{k}.npz"
            require(sha(path) == json.loads(path.with_suffix(".json").read_text())["prediction"],
                    "legacy prediction changed")
            with np.load(path) as archive:
                new.append(archive["prediction"])
        ix = list(d["model"]).index(model + "_ridge")
        for s, scheme in enumerate(SCHEMES):
            p[scheme, model + "_old"] = d["prediction"][s, :, :, ix].mean(axis=0)
            p[scheme, model] = np.mean([x[s] for x in new], axis=0)
    weighted = "esm2_8m_weighted_knn"
    ix = list(d["model"]).index(weighted)
    for s, scheme in enumerate(SCHEMES):
        p[scheme, weighted] = d["prediction"][s, :, :, ix].mean(axis=0)
    ref = {scheme: d["reference"][s].mean(axis=0) for s, scheme in enumerate(SCHEMES)}
    return totals("full", d["component"], d["target"], p, ref), check_exposure(d, "full")


def main():
    verify()
    require(get_inputs() == json.loads((HERE / "full_inputs.json").read_text()), "full input change")
    d = load_data()
    fits, _ = predictions(d)
    bundle, exposure = legacy_sums()
    exposure.extend(check_exposure(d, "matched"))
    for panel, ids, truth, schemes in panels(d, fits):
        p = {k: x.mean(axis=0)[ids] for k, x in fits.items() if k[0] in schemes}
        reference = {s: d["reference"][SCHEMES.index(s)].mean(axis=0)[ids] for s in schemes}
        bundle.update(totals(panel, d["component"][ids], truth, p, reference))
    with (HERE / "component_sums.npz").open("xb") as stream:
        np.savez_compressed(stream, **bundle)
    write_csv("exposure.csv", exposure)


if __name__ == "__main__":
    main()
