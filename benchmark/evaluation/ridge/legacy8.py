"""Replay the standalone legacy 8M branch on raw, column-scaled embeddings.

This branch matches _fit_ridge_predict in run_family_inductive_experiment.py.
The standalone legacy 8M model predates the row-normalized size comparisons.
"""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fit import (BENCH, DATA, HERE, OLD, SEEDS, SCHEMES, dense, metrics, require, sha,
                 verify, write_json)
from full import FULL, get_inputs


def predict(x, y, train, query, alphas):
    scaler = StandardScaler()
    z = scaler.fit_transform(x[train])
    q = scaler.transform(x[query])
    out = {}
    for a in alphas:
        model = Ridge(alpha=a, solver="lsqr", tol=1e-8, max_iter=10_000)
        model.fit(z, y[train])
        require(model.n_iter_[0] < 10_000, "LSQR iteration limit")
        out[a] = model.predict(q)
    return out


def fit_fold(x, data, s, k, i):
    y = data["target"]
    ids = data["fold"][s, k]
    train, valid, refit, test = dense.partitions(ids, i)
    comp = data["component"]
    if s == 0:
        for a, b in ((refit, test), (train, valid)):
            require(not np.intersect1d(comp[a], comp[b]).size, "component overlap")
    np.testing.assert_allclose(data["reference"][s, k, test], y[refit].mean(), rtol=0, atol=1e-12)
    reference = np.full(valid.sum(), y[train].mean())
    grid = OLD + tuple(10**(i/4) for i in range(9, 25))
    scores = {}

    def key(a):
        return -scores[a]["r2"], scores[a]["mse"], json.dumps({"alpha": a})

    for limit in range(6, 11):
        for a, p in predict(x, y, train, valid, grid).items():
            scores[a] = metrics(y[valid], p, reference)
            require(np.isfinite(scores[a]["r2"]), "invalid validation score")
        winner = min(scores, key=key)
        if winner != max(scores):
            break
        grid = tuple(10**(limit + j/4) for j in range(1, 5))
    old = min(OLD, key=key)
    preds = predict(x, y, refit, test, sorted({old, winner}))
    ix = list(data["model"]).index("esm2_8m_ridge")
    archived = data["prediction"][s, k, test, ix]
    diff = np.max(np.abs(archived-preds[old]))
    np.testing.assert_allclose(archived, preds[old], rtol=0, atol=1e-7)
    require(np.isfinite(preds[winner]).all(), "incomplete prediction")
    trace = dict(scheme=SCHEMES[s], seed=SEEDS[k], held_out=[i], validation=(i+1) % 5,
                 sizes=[int(m.sum()) for m in (train, valid, refit, test)], alpha=winner,
                 original_alpha=old, at_lower=winner == min(scores), at_upper=winner == max(scores),
                 candidates=scores)
    print(s, k, i, winner, diff, flush=True)
    return s, k, test, preds[winner], diff, trace


def main():
    verify()
    require(get_inputs() == json.loads((HERE / "full_inputs.json").read_text()), "different inputs")
    paths = [HERE / "legacy8.py", BENCH / "DepPLM-paper/code/run_family_inductive_experiment.py"]
    write_json(HERE / "legacy_inputs.json", {p.name: sha(p) for p in paths})
    with np.load(FULL) as archive:
        data = dict(archive)
    genes = data["gene"]
    np.testing.assert_array_equal(data["seed"], SEEDS)
    np.testing.assert_array_equal(data["scheme"], SCHEMES)
    raw = dense.read_embedding(DATA / "esm2_t6_8M_residue_chunked", genes.tolist(), 320)
    x = np.asarray(raw, dtype=np.float64)
    q = np.full(data["fold"].shape, np.nan)
    records = [[], [], []]
    errors = np.zeros(3)
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = [pool.submit(fit_fold, x, data, s, k, i) for s, k, i in product(range(2), range(3), range(5))]
        for task in tasks:
            s, k, test, predictions, diff, trace = task.result()
            q[s, k, test] = predictions
            records[k].append(trace)
            errors[k] = max(errors[k], diff)
    require(np.isfinite(q).all(), "incomplete fits")
    for k in range(3):
        path = HERE / f"full_esm2_8m_{k}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, prediction=q[:, k])
        write_json(path.with_suffix(".json"), dict(jobs=records[k], lower={}, prediction=sha(path),
                                                   replay_max_abs=errors[k]))


if __name__ == "__main__":
    main()
