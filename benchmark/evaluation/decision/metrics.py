"""Retrospective decision diagnostics for four ProtT5 heads, using matched OOF predictions."""
import argparse
import csv
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
RANK = Path(os.getenv("RANK", HERE.parent / "rank")).resolve()
RIDGE_DIR = Path(os.getenv("RIDGE_DIR", HERE.parent / "ridge")).resolve()
os.environ.setdefault("COMMON", str(HERE.parent / "rank_inputs/common_24Q4.csv"))
sys.path.insert(0, str(RANK))

import inputs as inp
import rank_gain as base

HEADS = ("MLP", "kNN", "Ridge+", "Ridge")
PAIRS = ((0, 2), (0, 1), (0, 3), (2, 1), (2, 3))
KNN = inp.ROOT / "BiB_revision_20261211/heads/simple_oof.npz"
EXPANDED = RIDGE_DIR / "prott5_expanded.npz"
INNER = RIDGE_DIR / "prott5_inner.npz"


def aligned(record, data):
    for k in ("gene", "fold"):
        np.testing.assert_array_equal(record[k], data[k])


def load():
    inp.require(inp.digest(KNN) == "d272ea69899e937689814f69632adad8efb3c5127a6aaab48385875460a4701b",
                "kNN source identity")
    data = inp.read_oof()
    with np.load(KNN) as archive:
        np.testing.assert_array_equal(archive["scheme"], ["component", "random"])
        np.testing.assert_array_equal(archive["split"], inp.SEEDS)
        np.testing.assert_array_equal(archive["method"], ["prott5_ridge", "prott5_weighted_knn"])
        for k in ("gene", "component", "target"):
            np.testing.assert_array_equal(archive[k], data[k])
        for k in ("reference", "fold"):
            np.testing.assert_array_equal(archive[k][0], data[k])
        np.testing.assert_allclose(archive["prediction"][0, :, :, 0], data[inp.RIDGE], rtol=0, atol=1e-12)
        knn = archive["prediction"][0, :, :, 1]
    with np.load(EXPANDED) as new:
        aligned(new, data)
        ridge = new["prediction"]
        inp.require(ridge.shape == data[inp.RIDGE].shape, "Ridge+ shape")
    preds = np.column_stack([data[inp.MLP].mean(axis=(0, 1)), knn.mean(axis=0),
                             ridge.mean(axis=0), data[inp.RIDGE].mean(axis=0)])
    inp.require(np.isfinite(preds).all(), "nonfinite predictions")
    return data, preds


def weights(codes):
    """First row of the first batch is the empirical sample."""
    n = codes.max() + 1
    rng = np.random.default_rng(base.SEED)
    yield np.ones((1, len(codes)), dtype=np.int32)
    for start in range(0, base.DRAWS, 32):
        keys = rng.integers(n, size=(min(32, base.DRAWS - start), n))
        counts = np.array([np.bincount(k, minlength=n) for k in keys], dtype=np.int32)
        yield counts[:, codes]


def budgets(order, w):
    """Precision for all budgets. Full sizes, truncated rank lists if all copies fit."""
    k = (w.sum(axis=1)[:, None] * np.array(base.CUTOFFS) + 99) // 100
    inp.require(np.all(k > 0), "empty sampling group")
    # Restrict computation to a prefix only once the largest requested k is covered.
    prefix = min(w.shape[1], int(k.max()) * 2)
    while prefix < w.shape[1] and any(np.any(w[:, ix[:prefix]].sum(axis=1) < k[:, -1]) for ix in order):
        prefix = min(w.shape[1], prefix * 2)
    selections = []
    actual = np.zeros((*k.shape, w.shape[1]), dtype=np.int32)
    for h, ix in enumerate(order):
        ix = ix[:prefix]
        copies = w[:, ix]
        offset = np.cumsum(copies, axis=1, dtype=np.int32) - copies
        kept = np.clip(k[:, :, None] - offset[:, None, :], 0, copies[:, None, :])
        np.testing.assert_array_equal(kept.sum(axis=2), k)
        if h == 0:
            actual[:, :, ix] = kept
        else:
            selections.append(np.minimum(actual[:, :, ix], kept).sum(axis=2) / k)
    return np.stack(selections, axis=-1)


def estimate(values):
    inp.require(np.isfinite(values).all(), "nonfinite estimate")
    return dict(estimate=values[0], **base.ci(values[1:]))


def contrasts(values):
    for j, head in enumerate(HEADS):
        yield head, values[:, j], False
    for a, b in PAIRS:
        yield f"{HEADS[a]} - {HEADS[b]}", values[:, a] - values[:, b], True


def score_panel(data, all_preds, panel, ix, y):
    genes = data["gene"][ix]
    status = inp.statuses(genes)
    comp, codes = np.unique(data["component"][ix], return_inverse=True)
    preds = all_preds[ix]
    masks = (status, ~status)
    order = [base.orders(genes[a], (y[a], *preds[a].T)) for a in masks]
    dec, prec = [], []
    for w in weights(codes):
        dec.append(base.decomposition(y, preds, status, w))
        prec.append(np.stack([budgets(lists, w[:, mask])
                              for lists, mask in zip(order, masks, strict=True)], axis=1))
    dec, prec = np.concatenate(dec), np.concatenate(prec)
    inp.require(len(dec) == len(prec) == base.DRAWS + 1, "incomplete draws")
    gains, precision, retrieval, seeds = [], [], [], []
    for key, values, paired in contrasts(dec):
        for j, term in enumerate(base.GAIN):
            gains.append(dict(panel=panel, contrast=key, term=term,
                              **estimate(values[:, j]), nonpositive_draws=""))
        if paired:
            den = values[:, 2]
            inp.require(np.all(den != 0), "undefined ratio")
            gains.append(dict(panel=panel, contrast=key, term="within_share",
                              **estimate(values[:, 1] / den), nonpositive_draws=int(np.sum(den[1:] <= 0))))
    for g, (label, mask) in enumerate(zip(inp.LABELS, masks, strict=True)):
        for h, name in enumerate(HEADS):
            rho = spearmanr(y[mask], preds[mask, h]).statistic
            for c, pct in enumerate(base.CUTOFFS):
                row = base.retrieval(genes[mask], y[mask], preds[mask, h], pct)
                np.testing.assert_equal(row["precision"], prec[0, g, c, h])
                retrieval.append(dict(panel=panel, group=label, head=name, spearman=rho, **row))
        for c, pct in enumerate(base.CUTOFFS):
            for key, values, _ in contrasts(prec[:, g, c]):
                precision.append(dict(panel=panel, group=label, percent=pct, contrast=key, **estimate(values)))
    for seed, mlp in zip(inp.SEEDS, data[inp.MLP].mean(axis=0)[:, ix], strict=True):
        item = base.decomposition(y, mlp[:, None], status, np.ones((1, len(ix))))[0, 0]
        for h in range(1, len(HEADS)):
            delta = item - dec[0, h]
            row = dict(panel=panel, training_seed=seed, comparator=HEADS[h],
                       delta_between=delta[0], delta_within=delta[1], delta_pooled=delta[2],
                       within_share=delta[1] / delta[2])
            for g, mask in enumerate(masks):
                value = base.retrieval(genes[mask], y[mask], mlp[mask], 5)["precision"]
                row["delta_precision5_" + ("common" if g == 0 else "unlisted")] = value - prec[0, g, 1, h]
            seeds.append(row)
    audit = dict(genes=len(ix), components=len(comp))
    return dict(decomposition=gains, precision=precision, retrieval=retrieval, training_seed_check=seeds), audit


def temporal(data, preds, panels):
    """Within every comparison fix gene membership, folds, predictions and references."""
    early, *late = panels
    common = np.intersect1d(late[0][1], late[1][1])
    rows = []
    for panel, ix, y, ref in late:
        np.testing.assert_allclose(ref, early[3][ix], atol=1e-12, rtol=0)
        shared, positions, _ = np.intersect1d(ix, common, return_indices=True)
        np.testing.assert_array_equal(shared, common)
        for label, pick in (("panel", np.arange(len(ix))),
                            ("intersection", positions)):
            sub = ix[pick]
            first, second = early[2][sub], y[pick]
            ref_sub = ref[pick]
            p = preds[sub]
            comp, codes = np.unique(data["component"][sub], return_inverse=True)
            losses = np.column_stack([(first - ref_sub)**2, (second - ref_sub)**2,
                                      (first - second)**2, (first[:, None] - p)**2,
                                      (second[:, None] - p)**2])
            sums = np.concatenate([w @ losses for w in weights(codes)])
            historical = 1 - sums[:, 2] / sums[:, 1]
            prefix = dict(panel=panel, universe=label, n=len(sub), components=len(comp))
            rows.append(dict(**prefix, head="Observed24", term="later", **estimate(historical)))
            for h, head in enumerate(HEADS):
                before = 1 - sums[:, 3 + h] / sums[:, 0]
                after = 1 - sums[:, 3 + len(HEADS) + h] / sums[:, 1]
                for key, values in (("24Q4", before), ("later", after), ("change", after - before)):
                    rows.append(dict(**prefix, head=head, term=key, **estimate(values)))
    return rows


def check_previous(tables):
    """Check every historical point estimate and confidence limit in the paired analysis."""
    checks = {}
    for key, fields, prior_name in (
            ("precision", ("panel", "group", "contrast"), "precision5"),
            ("decomposition", ("panel", "contrast", "term"), "decomposition")):
        observed = {tuple(row[k] for k in fields): row for row in tables[key]
                    if key != "precision" or row["percent"] == 5}
        errors = []
        with (RANK / "results" / f"{prior_name}.csv").open() as f:
            for old in csv.DictReader(f):
                cur = observed[tuple(old[k] for k in fields)]
                for term in ("estimate", "ci_low", "ci_high"):
                    name = "precision" if term == "estimate" and key == "precision" else term
                    errors.append(abs(cur[term] - float(old[name])))
        inp.require(len(errors) == (54 if key == "precision" else 90), "incomplete archived comparison")
        inp.require(max(errors) < 1e-12, "archived stat mismatch")
        checks[key] = dict(statistics=len(errors), max_diff=max(errors))
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results")
    out = parser.parse_args().out
    out.mkdir(exist_ok=True)
    inp.require(inp.digest(HERE / "PLAN.md") == (HERE / "PLAN.sha256").read_text().split()[0], "plan identity")
    data, preds = load()
    panels = list(inp.panels(data))
    files = [HERE / "PLAN.md", Path(__file__), inp.OOF, inp.TEMPORAL, inp.COMMON, KNN, EXPANDED,
             RANK / "inputs.py", RANK / "rank_gain.py", RANK / "results/precision5.csv",
             RANK / "results/decomposition.csv"]
    audit = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                 seed=base.SEED, draws=base.DRAWS, sha256={f.name: inp.digest(f) for f in files})
    tables = {}
    for panel, ix, y, _ in panels:
        outputs, audit[panel] = score_panel(data, preds, panel, ix, y)
        for key, rows in outputs.items():
            tables.setdefault(key, []).extend(rows)
        print(panel, audit[panel], flush=True)
    tables["transfer"] = temporal(data, preds, panels)
    audit["previous"] = check_previous(tables)
    for key, rows in tables.items():
        inp.write_csv(out / f"{key}.csv", rows)
    inp.write_json(out / "metrics_audit.json", audit)
    print(audit["previous"], flush=True)


if __name__ == "__main__":
    main()
