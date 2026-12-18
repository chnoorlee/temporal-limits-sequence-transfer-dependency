"""Aggregate blockwise OOF predictions on the training server. Keep rows private."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from replay import write

PREV = Path(os.environ["PREV"])
ORIG = Path(os.environ["ORIG"])
SRC = PREV / "inputs"
ROOT = Path(os.environ["DEPPROJ"])
BUDGET = (1, 5, 10)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"wrong digest for {path}")


def validate(rec):
    choices = []
    assert len(rec["traces"]) == 4
    for ix, trajectory in enumerate(rec["traces"]):
        scores = []
        for ep, s in enumerate(trajectory["history"], 1):
            scores.append((s["res"], ix, ep))
            if ep - min(scores)[2] >= 5:
                break
        assert ep == 30 or ep - min(scores)[2] == 5
        choices.append(min(scores))
    assert list(min(choices)) == rec["best"]["res"]


def terms(p, y):
    ok = np.isfinite(y)
    n = ok.sum(1)
    assert n.min() > 0
    def center(z):
        mu = np.where(ok, z, 0).sum(1) / n
        return np.where(ok, z - mu[:, None], 0)
    a, b = center(p), center(y)
    return np.column_stack([np.square(b).sum(1), np.square(a-b).sum(1),
                            np.square(a).sum(1), (a*b).sum(1)])


def scores(stats):
    sst, err, p2, py = stats.T
    assert np.all(sst > 0)
    r = np.divide(py, np.sqrt(sst*p2), out=np.full_like(sst, np.nan), where=p2 > 0)
    return dict(r2=1-err.sum()/sst.sum(), r=np.nanmean(r)), r


def ensemble(d, emb, y, cf, folds, hashes):
    pred = np.zeros_like(y, dtype="f8")
    records, runs = [], []
    for ss, fold in enumerate(folds, 42):
        for ts in range(42, 45):
            p = np.full_like(pred, np.nan)
            for c in range(5):
                ic = np.flatnonzero(cf == c)
                for g in range(5):
                    name = f"{emb}_s{ss}t{ts}g{g}c{c}"
                    f = d/"jobs"/(name+".npz")
                    rec = json.loads(f.with_suffix(".json").read_text())
                    assert rec["name"] == name
                    assert rec["meta"]["data"] == hashes["inputs.json"]
                    assert rec["meta"]["program"] == hashes["cross.py"]
                    verify(f, rec["digest"])
                    validate(rec)
                    with np.load(f) as z:
                        ig = np.flatnonzero(fold == g)
                        np.testing.assert_array_equal(z["cell"], ic)
                        np.testing.assert_array_equal(z["gene"], ig)
                        p[np.ix_(ig, ic)] = z["res"]
                    err, idx, ep = rec["best"]["res"]
                    records.append(dict(job=name, digest=rec["digest"], index=idx,
                                        epoch=ep, val_error=err))
            assert np.isfinite(p).all()
            pred += p
            u = sum(terms(p[:, cf == c], y[:, cf == c]) for c in range(5))
            runs.append(dict(encoder=emb, split=ss, training=ts, **scores(u)[0]))
    return pred/9, records, runs


def membership(a, ok, k):
    """Fractional membership implements independent random resolution of boundary ties."""
    x = np.where(ok, a, np.inf)
    idx = np.arange(len(k))
    cuts = np.partition(x, np.unique(k - 1), axis=1)[idx, k - 1, None]
    before = x < cuts
    at = x == cuts
    slots = k - before.sum(1)
    ntie = at.sum(1)
    assert (slots > 0).all() and np.all(ntie >= slots)
    weights = before + at * (slots / ntie)[:, None]
    np.testing.assert_allclose(weights.sum(1), k)
    return weights, np.count_nonzero(ntie > slots)


def ranking(p, y, lin, rng):
    ix = np.arange(len(lin))
    by_lin = np.empty_like(p)
    for group in np.unique(lin):
        subset = np.flatnonzero(lin == group)
        ix[subset] = rng.permutation(subset)
        by_lin[:, subset] = p[:, subset].mean(1, keepdims=True)
    assert np.array_equal(lin, lin[ix]) and len(np.unique(ix)) == len(ix)
    ok = np.isfinite(y)
    n = ok.sum(1)
    results, counts = [], []
    for pct in BUDGET:
        k = (n*pct + 99)//100
        actual, nt = membership(y, ok, k)
        values = [k/n]
        for kind, x in zip(("fitted", "shuffle", "lineage"), (p, p[:, ix], by_lin)):
            weights, tp = membership(x, ok, k)
            values.append((weights*actual).sum(1)/k)
            counts.append(dict(percent=pct, kind=kind, measured_ties=nt, predicted_ties=tp,
                               min_quota=k.min(), max_quota=k.max()))
        results.append(np.column_stack(values))
    return np.stack(results, axis=1), counts


def bins(values):
    assert np.all(np.isfinite(values))
    z = np.empty(len(values), dtype=np.int8)
    for i, sub in enumerate(np.array_split(np.argsort(values, kind="stable"), 5)):
        z[sub] = i
    return z


def summarize(emb, pred, y, cf, lin):
    rng = np.random.default_rng(20261221)
    block_stats, cross_bins, rankings, ties, fold_scores = [], [], [], [], []
    for c in range(5):
        mask = cf == c
        yc, pc = y[:, mask], pred[:, mask]
        stat = terms(pc, yc)
        block_stats.append(stat)
        cross_bins.append(bins(np.nanvar(y[:, ~mask], axis=1)))
        retrieval, counts = ranking(pc, yc, lin[mask], rng)
        rankings.append(retrieval)
        ties.extend(dict(encoder=emb, fold=c, **v) for v in counts)
        fold_scores.append(dict(encoder=emb, fold=c, cells=mask.sum(),
                                observed=np.isfinite(yc).sum(), **scores(stat)[0]))
    stats = np.stack(block_stats, axis=1)
    reference = stats.sum(1)
    obs_bins = bins(reference[:, 0]/np.isfinite(y).sum(1))
    metrics, r = scores(reference)
    print(emb, metrics, flush=True)
    return dict(sst=stats[:, :, 0], sse=stats[:, :, 1], r=r, obs=obs_bins,
                other=np.array(cross_bins).T, rank=np.mean(rankings, axis=0)), ties, fold_scores


def analyze(case):
    d = ORIG if case == "A" else Path(case)
    out = Path("results") / case
    out.mkdir(parents=True, exist_ok=True)
    hashes = dict(line.split()[::-1] for line in (d/"frozen.sha256").read_text().splitlines())
    for name, h in hashes.items():
        verify(d/name, h)
    manifest = json.loads((d/"inputs.json").read_text())
    for name, h in manifest["files"].items():
        verify(d/name, h)
    for name in ("roster.npz", "y.npy"):
        verify(SRC/name, manifest["original_inputs"][name])
    def read(name):
        rel = "data/processed/" + name + ".txt"
        verify(ROOT/rel, manifest["source"][rel])
        return (ROOT/rel).read_text().splitlines()
    by_cell = dict(zip(read("cell_lines"), read("lineages"), strict=True))
    with np.load(SRC/"roster.npz") as roster:
        folds, comp = roster["fold"], roster["component"]
        lin = np.array([by_cell[x] for x in roster["cell"]])
    y = np.load(SRC/"y.npy").astype("f8")
    assert y.shape == (17765, 1103) and np.isfinite(y).sum() == 19455759
    cf = np.load(d/"features/cf.npy")
    if case in ("seen", "pure"):
        np.testing.assert_array_equal(cf, np.load(ORIG/"features/cf.npy"))
        orig = json.loads((ORIG/"inputs.json").read_text())
        for a, b in zip(manifest["checks"], orig["checks"], strict=True):
            assert a["fit"] == b["fit"] and a["test"] == b["test"]
            assert a["test_overlap"] == (a["donors"] if case == "seen" else 0)
    ties, runs, files, by_fold = [], [], [], []
    for emb in ("prot", "esm"):
        pred, records, grid = ensemble(d, emb, y, cf, folds, hashes)
        stats, counts, details = summarize(emb, pred, y, cf, lin)
        if case == "A":
            with np.load(d/"results/summary.npz") as orig:
                j = list(orig["names"]).index(emb+"_res")
                np.testing.assert_allclose(stats["sse"].sum(1), orig["sse"][:, j], rtol=1e-9)
                np.testing.assert_allclose(stats["r"], orig["r"][:, j], atol=1e-9)
        np.savez_compressed(out/(emb+".npz"), component=comp, **stats)
        files.extend(records)
        ties.extend(counts)
        by_fold.extend(details)
        runs.extend(grid)
    assert len({v["job"] for v in files}) == len(files) == 450
    for key, rows in (("jobs",files), ("grid",runs), ("ties",ties), ("folds",by_fold)):
        write(out/(key+".csv"), rows)
    print("verified", case, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("A", "pure", "seen", "B", "C"))
    analyze(parser.parse_args().case)
