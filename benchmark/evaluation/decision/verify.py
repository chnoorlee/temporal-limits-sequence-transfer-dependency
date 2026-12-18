"""Check full paired bootstrap results via explicit gene copies and centred predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from metrics import HERE, HEADS, inp, load


def table(directory, key):
    with (directory / f"{key}.csv").open() as handle:
        return list(csv.DictReader(handle))


def error(obs, values):
    expected = np.r_[values[0], np.percentile(values[1:], [2.5, 97.5])]
    recorded = np.array([float(obs[k]) for k in ("estimate", "ci_low", "ci_high")])
    np.testing.assert_allclose(expected, recorded, rtol=0, atol=1e-11)
    return float(np.max(np.abs(expected - recorded)))


def contrast(row, values):
    first, *second = row["contrast"].split(" - ")
    out = values[:, HEADS.index(first)]
    if second:
        out = out - values[:, HEADS.index(second[0])]
    return out


def samples(components):
    seq, code = np.unique(components, return_inverse=True)
    rng = np.random.default_rng(260206)
    yield np.ones(len(code), dtype=np.int64)
    for _ in range(5000):
        drawn = rng.choice(len(seq), len(seq), replace=True)
        yield np.bincount(drawn, minlength=len(seq))[code]


def copies(order, counts, k):
    """Use unique indices in the expanded panel to match copies of the same gene."""
    perm = counts[order]
    stop = np.searchsorted(perm.cumsum(), k, side="left") + 1
    rows = order[:stop]
    lengths = perm[:stop]
    start = np.repeat(lengths.cumsum() - lengths, lengths)
    return np.repeat(rows, lengths)[:k] * (k + 1) + np.arange(k) - start[:k]


def check_panel(out, number):
    d, pred = load()
    panel, ix, y, _ = list(inp.panels(d))[number]
    gene, p = d["gene"][ix], pred[ix]
    common = inp.statuses(gene)
    masks = (common, ~common)
    ranks = [[np.array(sorted(np.flatnonzero(mask), key=lambda i: (v[i], gene[i])))
              for v in (y, *p.T)] for mask in masks]
    precision = np.empty((5001, 2, 3, 4))
    dec = np.empty((5001, 4, 3))
    for i, w in enumerate(samples(d["component"][ix])):
        rows = np.repeat(np.arange(len(ix)), w)
        obs, scores, status = y[rows], p[rows], common[rows]
        total = np.sum((obs - obs.mean())**2)
        pooled = 1 - np.sum((scores - obs[:, None])**2, axis=0) / total
        within = np.zeros(4)
        for g, mask in enumerate((status, ~status)):
            centered = obs[mask] - obs[mask].mean()
            fitted = scores[mask] - scores[mask].mean(axis=0)
            within += (np.sum(centered**2) - np.sum((fitted - centered[:, None])**2, axis=0)) / total
            ks = np.ceil(mask.sum() * np.array([.01, .05, .10])).astype(int)
            actual, *predicted = (copies(rank, w, ks[-1]) for rank in ranks[g])
            for h, order in enumerate(predicted):
                for b, k in enumerate(ks):
                    precision[i, g, b, h] = len(np.intersect1d(actual[:k], order[:k], assume_unique=True)) / k
        dec[i] = np.column_stack((pooled - within, within, pooled))
    errors = []
    for row in table(out, "precision"):
        if row["panel"] == panel:
            a = inp.LABELS.index(row["group"])
            b = (1, 5, 10).index(int(row["percent"]))
            errors.append(error(row, contrast(row, precision[:, a, b])))
    for row in table(out, "decomposition"):
        if row["panel"] == panel:
            series = contrast(row, dec)
            if row["term"] == "within_share":
                np.testing.assert_equal(int(row["nonpositive_draws"]), int(np.sum(series[1:, 2] <= 0)))
                values = series[:, 1] / series[:, 2]
            else:
                values = series[:, ("between", "within", "pooled").index(row["term"])]
            errors.append(error(row, values))
    inp.require(len(errors) == 86, "check coverage")
    return panel, dict(rows=len(errors), max_diff=max(errors))


def check_temporal(out):
    data, pred = load()
    _, *late = inp.panels(data)
    shared = set(late[0][1]).intersection(late[1][1])
    entries = table(out, "transfer")
    errors = []
    for panel, idx, y, _ in late:
        for label in ("panel", "intersection"):
            keep = np.array([label == "panel" or j in shared for j in idx])
            ix = idx[keep]
            y0, y1 = data["target"][ix], y[keep]
            x = pred[ix]
            ref = np.mean(data["reference"][:, ix], axis=0)
            values = np.empty((5001, 9))
            for m, w in enumerate(samples(data["component"][ix])):
                for offset, obs in ((0, y0), (4, y1)):
                    denom = w @ ((obs - ref)**2)
                    values[m, offset:offset+4] = 1 - w @ ((x - obs[:, None])**2) / denom
                values[m, -1] = 1 - w @ ((y1 - y0)**2) / (w @ ((y1 - ref)**2))
            for row in entries:
                if (row["panel"], row["universe"]) != (panel, label):
                    continue
                np.testing.assert_equal(int(row["n"]), len(ix))
                if row["head"] == "Observed24":
                    v = values[:, -1]
                else:
                    i = HEADS.index(row["head"])
                    v = {"24Q4": values[:, i], "later": values[:, i+4],
                         "change": values[:, i+4] - values[:, i]}[row["term"]]
                errors.append(error(row, v))
    inp.require(len(errors) == 52, "incomplete transfer replay")
    return "transfer", dict(rows=len(errors), max_diff=max(errors))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results")
    out = parser.parse_args().out
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(check_panel, out, i) for i in range(3)]
        jobs.append(pool.submit(check_temporal, out))
        audit = dict(job.result() for job in jobs)
    audit["script"] = inp.digest(Path(__file__))
    inp.write_json(out / "independent_replay.json", audit)
    print(audit)


if __name__ == "__main__":
    main()
