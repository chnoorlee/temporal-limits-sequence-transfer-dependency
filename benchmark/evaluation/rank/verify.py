"""Check all gain and precision intervals with an explicit bootstrap over row copies."""
import argparse
import csv
from math import ceil, log2
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from inputs import HERE, LABELS, MLP, RIDGE, panels, read_oof, statuses, write_json


def copies(order, weights, k):
    # Encode the first k expanded rows as (gene id, occurrence within gene).
    sorted_w = weights[order]
    expanded = np.repeat(order, sorted_w)[:k]
    first = (sorted_w.cumsum() - sorted_w)[sorted_w > 0]
    occurrence = np.arange(k) - np.repeat(first, np.diff(np.r_[first, sorted_w.sum()]))[:k]
    return expanded * (k+1) + occurrence


def centered(y, p, group):
    total = np.sum((y - y.mean())**2)
    pooled = 1 - np.sum((p - y[:, None])**2, axis=0)/total
    within = np.zeros(2)
    for mask in (group, ~group):
        obs = y[mask] - y[mask].mean()
        pred = p[mask] - p[mask].mean(axis=0)
        within += np.sum(obs**2) - np.sum((pred-obs[:, None])**2, axis=0)
    return np.array([pooled - within/total, within/total, pooled])


def audit(out, d, panel, ix, y):
    def rows(name):
        with (out / (name + ".csv")).open(newline="") as f:
            return [r for r in csv.DictReader(f) if r["panel"] == panel]

    def check(a, b):
        x = np.max(np.abs(np.asarray(a, dtype=float)-np.asarray(b, dtype=float)))
        np.testing.assert_allclose(x, 0, atol=1e-12)
        errors.append(x)

    genes = d["gene"][ix]
    status = statuses(genes)
    group = {LABELS[0]: status, LABELS[1]: ~status}
    pred = {"MLP": np.mean(d[MLP][:, :, ix].reshape(9, -1), axis=0), "Ridge": d[RIDGE][:, ix].mean(axis=0)}
    p = np.column_stack(list(pred.values()))
    seq, code = np.unique(d["component"][ix], return_inverse=True)
    errors = []
    orders = {}
    for label, mask in group.items():
        orders[label] = [np.array(sorted(np.flatnonzero(mask), key=lambda i: (v[i], genes[i])))
                         for v in (y, *pred.values())]
    retrieval = rows("retrieval")
    check(len(retrieval), 12)
    ties = 0
    for row in retrieval:
        mask, head = group[row["group"]], row["head"]
        true, mlp, ridge = orders[row["group"]]
        ranking = mlp if head == "MLP" else ridge
        n = len(true)
        k = ceil(n*int(row["percent"])/100)
        positives = set(true[:k])
        score = [int(i in positives) for i in ranking[:k]]
        discounts = [1/log2(i+2) for i in range(k)]
        tied = [v[r[k-1]] == v[r[k]] for v, r in [(y, true), (pred[head], ranking)]]
        check(tied, [row[key] == "True" for key in ("observed_boundary_tie", "predicted_boundary_tie")])
        ties += int(any(tied))
        check([row[key] for key in ("n", "k", "hits", "precision", "expected", "enrichment", "ndcg", "spearman")],
              [n, k, sum(score), sum(score)/k, k/n, sum(score)*n/(k*k),
               np.dot(score, discounts)/sum(discounts),
               np.corrcoef(rankdata(y[mask]), rankdata(pred[head][mask]))[0, 1]])

    rng = np.random.default_rng(260206)
    gain = np.empty((5001, 3, 2))
    precisions = {name: np.empty((5001, 2)) for name in group}
    for b in range(5001):
        sample = np.arange(len(seq)) if b == 0 else rng.choice(len(seq), len(seq), replace=True)
        w = np.bincount(sample, minlength=len(seq))[code]
        expanded = np.repeat(np.arange(len(y)), w)
        gain[b] = centered(y[expanded], p[expanded], status[expanded])
        for name, mask in group.items():
            k = ceil(w[mask].sum()/20)
            true, *rankings = (copies(order, w, k) for order in orders[name])
            precisions[name][b] = [len(np.intersect1d(true, rank, assume_unique=True))/k for rank in rankings]

    for file, length in (("decomposition", 10), ("precision5", 6)):
        entries = rows(file)
        check(len(entries), length)
        for row in entries:
            if file == "precision5":
                values = precisions[row["group"]]
            else:
                term = row["term"]
                if term == "within_share":
                    diff = gain[:, :, 0] - gain[:, :, 1]
                    values = np.column_stack((diff[:, 1]/diff[:, 2], np.zeros(len(diff))))
                else:
                    values = gain[:, ["between", "within", "pooled"].index(term)]
            x = {"MLP": values[:, 0], "Ridge": values[:, 1], "MLP - Ridge": values[:, 0] - values[:, 1]}[row["contrast"]]
            check([row.get("estimate", row.get("precision")), row["ci_low"], row["ci_high"]],
                  [x[0], *np.percentile(x[1:], [2.5, 97.5])])
    return dict(draws=5000, top_cutoff_ties=ties, largest_difference=max(errors))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "results")
    out = parser.parse_args().output
    d = read_oof()
    results = {}
    for panel, ix, y, _ in panels(d):
        results[panel] = audit(out, d, panel, ix, y)
        print(panel, results[panel], flush=True)
    write_json(out / "independent_checks.json", results)


if __name__ == "__main__":
    main()
