"""Legacy 17,768-gene sensitivity, separate from the matched primary analysis."""
import csv
from itertools import product
import json
import sys

import numpy as np

import fit
from fit import (BASE, HERE, SCHEMES, SEEDS, dense, fit_pair, matrix_for, metrics, require,
                 sha, verify, write_json)
from score import ci, pair_intervals, write_csv


FULL = BASE / "run_02/predictions.npz"
MODELS = ["aac_length", "dipeptide_aac_length", "esm2_8m", "esm2_650m",
          "esm2_8m_plus_dipeptide", "esm2_650m_plus_dipeptide"]
PAIRS = [("dipeptide_aac_length", "aac_length"),
         ("esm2_8m", "dipeptide_aac_length"), ("esm2_650m", "dipeptide_aac_length"),
         ("esm2_650m", "esm2_8m"),
         ("esm2_8m_plus_dipeptide", "esm2_8m"), ("esm2_650m_plus_dipeptide", "esm2_650m")]


def get_inputs():
    require(sha(HERE / "FULL_PLAN.md") == (HERE / "FULL_PLAN.sha256").read_text().split()[0],
            "full protocol changed")
    return {p.name: sha(p) for p in (FULL, HERE / "full.py", HERE / "score.py", HERE / "FULL_PLAN.md")}


def lower(x, data):
    q = np.empty_like(data["reference"])
    alphas = [10.**i for i in range(-6, 3)] + [10.**(i/4) for i in range(9, 25)]
    y = data["target"]
    choices = []
    for s, k, i in product(range(2), range(3), range(5)):
        ids = data["fold"][s, k]
        ti, vi, tr, te = dense.partitions(ids, i)
        p = dense.ridge_predictions(x, y, ti, vi, tuple(alphas))
        alpha = min(alphas, key=lambda a: (np.mean((p[a]-y[vi])**2), a))
        q[s, k, te] = dense.ridge_predictions(x, y, tr, te, (alpha,))[alpha]
        choices.append(dict(scheme=SCHEMES[s], seed=SEEDS[k], fold=i, alpha=alpha))
    return q, choices


def worker(name, split):
    with np.load(FULL) as d:
        data = dict(d)
    genes = data["gene"]
    require(len(genes) == 17768 and len(np.unique(data["component"])) == 11577, "full roster")
    np.testing.assert_array_equal(data["seed"], SEEDS)
    np.testing.assert_array_equal(data["scheme"], SCHEMES)
    y = data["target"]
    ids = data["fold"]
    x = matrix_for(name.split("_plus")[0], genes)
    if "_plus" in name:
        x = np.column_stack((x, matrix_for("dipeptide_aac_length", genes)))
    original = np.full((2, len(y)), np.nan)
    pred = np.full_like(original, np.nan)
    records = []
    for s, i in product(range(2), range(5)):
        te, p, old, trace = fit_pair(name, x, y, data["component"], ids[s, split], [i], s == 0)
        np.testing.assert_allclose(data["reference"][s, split, te], y[~te].mean(), rtol=0, atol=1e-12)
        original[s, te] = old
        pred[s, te] = p
        records.append(dict(scheme=SCHEMES[s], seed=SEEDS[split], **trace))
    key = list(data["model"]).index(name + "_ridge")
    hist = data["prediction"][:, split, :, key]
    require(np.isfinite(pred).all(), "missing full predictions")
    np.testing.assert_allclose(original, hist, rtol=0, atol=1e-7)
    out = HERE / f"full_{name}_{split}.npz"
    arrays = dict(prediction=pred)
    info = {}
    if name == "aac_length" and split == 0:
        for roster, q in [("full", data), ("matched", fit.load_data())]:
            low, info[roster] = lower(matrix_for(name, q["gene"]), q)
            arrays[roster] = low
    with out.open("xb") as f:
        np.savez_compressed(f, **arrays)
    write_json(out.with_suffix(".json"), dict(jobs=records, lower=info, prediction=sha(out),
                                              replay_max_abs=float(np.max(np.abs(original-hist)))))
    print(name, split, np.max(np.abs(original-hist)), flush=True)


def summarize():
    with np.load(FULL) as d:
        data = dict(d)
    ensemble = {}
    rows = []
    for name in MODELS:
        preds = []
        for k in range(3):
            path = HERE / f"full_{name}_{k}.npz"
            trace = json.loads(path.with_suffix(".json").read_text())
            require(sha(path) == trace["prediction"], "prediction hash")
            with np.load(path) as a:
                preds.append(a["prediction"])
            for r in trace["jobs"]:
                rows.append(dict(method=name, scheme=r["scheme"], seed=r["seed"], fold=r["held_out"][0],
                                 alpha=r["alpha"], old=r["original_alpha"], at_upper=r["at_upper"],
                                 at_lower=r["at_lower"]))
        ensemble[name] = np.mean(preds, axis=0)
        column = list(data["model"]).index(name + "_ridge")
        ensemble[name + "_old"] = data["prediction"][:, :, :, column].mean(axis=1)
    write_csv("full_alpha.csv", rows)
    column = list(data["model"]).index("esm2_8m_weighted_knn")
    ensemble["esm2_8m_weighted_knn"] = data["prediction"][:, :, :, column].mean(axis=1)
    low_rows = []
    with np.load(HERE / "full_aac_length_0.npz") as q, np.load(HERE / "aac_length.npz") as m:
        for roster, cohort, primary in [("full", data, ensemble["aac_length"]),
                                        ("matched", fit.load_data(), m["prediction"].mean(axis=1))]:
            for s, scheme in enumerate(SCHEMES):
                low = q[roster][s].mean(axis=0)
                ref = cohort["reference"][s].mean(axis=0)
                old = metrics(cohort["target"], primary[s], ref)["r2"]
                new = metrics(cohort["target"], low, ref)["r2"]
                low_rows.append(dict(roster=roster, scheme=scheme, primary=old, lower=new, delta=new-old))
    write_csv("aac_lower.csv", low_rows)
    y, reference = data["target"], data["reference"].mean(axis=1)
    p = np.stack(list(ensemble.values()), axis=-1)
    draws = pair_intervals((p-y[None, :, None])**2, (reference-y[None, :])**2, data["component"])
    results, comparisons, numeric = [], [], {}
    estimates = {}
    for k, method in enumerate(ensemble):
        for s, scheme in enumerate(SCHEMES):
            point = metrics(y, p[s, :, k], reference[s])
            key = f"full__{scheme}__{method}"
            estimates[scheme, method] = point["r2"], draws[:, s, k]
            numeric[key] = draws[:, s, k]
            results.append(dict(panel="full", scheme=scheme, method=method, **point, **ci(draws[:, s, k])))

    def pair(a, b):
        u, v = estimates[a], estimates[b]
        comparisons.append(dict(panel="full", design_a=a[0], method_a=a[1], design_b=b[0], method_b=b[1],
                                n=len(y), delta=u[0]-v[0], **ci(u[1]-v[1])))

    for method in ensemble:
        pair(("random", method), ("component", method))
    for scheme, (a, b) in product(SCHEMES, PAIRS + [(k, k + "_old") for k in MODELS]):
        pair((scheme, a), (scheme, b))
    write_csv("full_scores.csv", results)
    write_csv("full_contrasts.csv", comparisons)
    with (HERE / "full_bootstrap.npz").open("xb") as f:
        np.savez_compressed(f, **numeric)


if __name__ == "__main__":
    mode = sys.argv[1]
    lock = HERE / "full_inputs.json"
    if mode == "lock":
        verify()
        write_json(lock, get_inputs())
    else:
        require(get_inputs() == json.loads(lock.read_text()), "different inputs")
        if mode == "score":
            verify()
            summarize()
        else:
            worker(mode, int(sys.argv[2]))
