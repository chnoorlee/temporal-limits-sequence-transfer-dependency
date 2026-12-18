"""Paired sequence-component bootstrap of conditional retrieval and pooled gains."""
import argparse
import csv
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import spearmanr

from inputs import (BIOLOGY, COMMON, HERE, LABELS, MLP, OOF, RIDGE, SEEDS, TEMPORAL,
                    digest, panels, read_oof, require, statuses, write_csv, write_json)

DRAWS, SEED = 5000, 260206
HEADS = ("MLP", "Ridge")
GAIN = ("between", "within", "pooled")
CUTOFFS = (1, 5, 10)


def orders(genes, scores):
    return [np.lexsort((genes, x)) for x in scores]


def retrieval(genes, y, p, pct):
    a, b = orders(genes, (y, p))
    n = len(genes)
    k = (n * pct + 99) // 100
    hit = np.isin(b[:k], a[:k])
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    return dict(percent=pct, n=n, k=k, hits=int(hit.sum()), precision=hit.mean(), expected=k / n,
                enrichment=hit.mean() / (k / n), ndcg=discount @ hit / discount.sum(),
                observed_boundary_tie=bool(y[a[k - 1]] == y[a[k]]) if k < n else False,
                predicted_boundary_tie=bool(p[b[k - 1]] == p[b[k]]) if k < n else False)


def precision5(order, w):
    # Copies of a gene are consecutive and identically ordered on both sides.
    # Count shared copies, including partial membership at either cutoff.
    k = (w.sum(axis=1) * 5 + 99) // 100
    require(np.all(k > 0), "empty stratum")
    def selected(idx):
        weight = w[:, idx]
        preceding = np.cumsum(weight, axis=1, dtype=np.int32) - weight
        out = np.empty_like(w)
        out[:, idx] = np.clip(k[:, None] - preceding, 0, weight)
        np.testing.assert_array_equal(out.sum(axis=1), k)
        return out
    actual = selected(order[0])
    return np.column_stack([np.minimum(actual, selected(idx)).sum(axis=1) / k for idx in order[1:]])


def decomposition(y, preds, status, w):
    # Calculate total variation, deviations of group means and within-group error
    # from weighted sums. One row of w is a resampled panel.
    err = preds - y[:, None]
    n = w.sum(axis=1)
    mean = (w @ y) / n
    t = w @ (y ** 2) - n * mean ** 2
    between_ss = np.zeros(len(w))
    bias_ss = np.zeros((len(w), preds.shape[1]))
    for group in (status, ~status):
        wt = w[:, group]
        count = wt.sum(axis=1)
        require(np.all(count > 0), "empty group")
        between_ss += count * ((wt @ y[group]) / count - mean) ** 2
        bias_ss += (wt @ err[group]) ** 2 / count[:, None]
    pooled = 1 - (w @ (err ** 2)) / t[:, None]
    between = (between_ss[:, None] - bias_ss) / t[:, None]
    return np.stack([between, pooled - between, pooled], axis=2)


def check_archived(panel, status, y, ref, preds, dec):
    source = BIOLOGY / "results"
    errors = {}
    for name, p, score in zip(HEADS, preds.T, dec, strict=True):
        with (source / "status_decomposition.csv").open(newline="") as f:
            row, = [r for r in csv.DictReader(f)
                    if r["panel"] == panel and r["predictor"] == "ProtT5 " + name]
        t = np.sum((y - y.mean())**2)
        ws = sum(np.sum((y[m] - y[m].mean())**2) for m in (status, ~status))
        expected = [float(row[k]) for k in ["between_status_variance_fraction", "between_gain_over_total_sst",
                                             "within_gain_over_total_sst", "pooled_r2_centered",
                                             "within_status_both_centered_r2"]]
        errors[name + "_partition"] = np.max(np.abs(np.r_[1 - ws/t, score, score[1]*t/ws] - expected))
        for label, mask in zip(("all", *LABELS), (np.ones_like(status), status, ~status), strict=True):
            with (source / "status_scores.csv").open(newline="") as f:
                row, = [r for r in csv.DictReader(f)
                        if r["panel"] == panel and r["status"] == label and r["predictor"] == "ProtT5 " + name]
            a, b = y[mask], p[mask]
            e, sst = b - a, np.sum((a - a.mean())**2)
            require(len(a) == int(row["n"]), "archived stratum count")
            measures = dict(observed_mean=a.mean(), predicted_mean=b.mean(), pearson_r=np.corrcoef(a, b)[0, 1],
                            r2_group_centered=1-e@e/sst, r2_benchmark_ref=1-e@e/np.sum((a-ref[mask])**2),
                            r2_both_centered=1-np.sum((e-e.mean())**2)/sst, mae=np.abs(e).mean(),
                            mean_error=e.mean())
            errors[name + "_" + label] = max(abs(value - float(row[k])) for k, value in measures.items())
    require(max(errors.values()) < 1e-12, "archived statistic mismatch")
    return errors


def ci(samples):
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(ci_low=low, ci_high=high)


def evaluate(data, panel, ix, y, ref):
    genes = data["gene"][ix]
    status = statuses(genes)
    comp, code = np.unique(data["component"][ix], return_inverse=True)
    m = data[MLP].mean(axis=0)[:, ix]
    preds = np.column_stack([data[MLP].mean(axis=(0, 1))[ix], data[RIDGE].mean(axis=0)[ix]])
    dec = decomposition(y, preds, status, np.ones((1, len(y))))[0]
    audit = dict(genes=len(ix), components=len(comp), archive_error=check_archived(panel, status, y, ref, preds, dec))
    masks = (status, ~status)
    order = [orders(genes[a], [y[a], *preds[a].T]) for a in masks]
    precision = np.array([precision5(key, np.ones((1, a.sum()), dtype=np.int32))[0]
                          for key, a in zip(order, masks, strict=True)])
    rng = np.random.default_rng(SEED)
    db, pb = [], []
    for start in range(0, DRAWS, 32):
        size = min(32, DRAWS - start)
        keys = rng.integers(0, len(comp), size=(size, len(comp)))
        counts = np.array([np.bincount(k, minlength=len(comp)) for k in keys], dtype=np.int32)
        w = counts[:, code]
        db.append(decomposition(y, preds, status, w))
        pb.append(np.stack([precision5(key, w[:, a]) for key, a in zip(order, masks, strict=True)], axis=1))
    dec_boot = np.concatenate(db, axis=0)
    prec_boot = np.concatenate(pb, axis=0)
    require(np.isfinite(dec_boot).all() and np.isfinite(prec_boot).all(), "non-finite bootstrap")

    ranking, primary, gains, sensitivity = [], [], [], []
    for pos, (label, a) in enumerate(zip(LABELS, masks, strict=True)):
        for j, (name, pred) in enumerate(zip(HEADS, preds.T, strict=True)):
            rho = spearmanr(y[a], pred[a]).statistic
            for pct in CUTOFFS:
                row = retrieval(genes[a], y[a], pred[a], pct)
                ranking.append(dict(panel=panel, group=label, head=name, spearman=rho, **row))
                if pct == 5:
                    np.testing.assert_allclose(row["precision"], precision[pos, j], atol=1e-14)
                    primary.append(dict(panel=panel, group=label, contrast=name, precision=precision[pos, j],
                                        **ci(prec_boot[:, pos, j])))
        primary.append(dict(panel=panel, group=label, contrast="MLP - Ridge",
                            precision=precision[pos, 0]-precision[pos, 1],
                            **ci(prec_boot[:, pos, 0]-prec_boot[:, pos, 1])))
    for j, name in enumerate((*HEADS, "MLP - Ridge")):
        point = dec[j] if j < 2 else dec[0] - dec[1]
        draws = dec_boot[:, j] if j < 2 else dec_boot[:, 0] - dec_boot[:, 1]
        for col, key in enumerate(GAIN):
            gains.append(dict(panel=panel, contrast=name, term=key, estimate=point[col], **ci(draws[:, col])))
    audit["nonpositive_delta_draws"] = int(np.sum(draws[:, 2] <= 0))
    require(not np.any(draws[:, 2] == 0), "undefined share")
    gains.append(dict(panel=panel, contrast="MLP - Ridge", term="within_share", estimate=point[1]/point[2],
                      **ci(draws[:, 1]/draws[:, 2])))
    for seed, mlp in zip(SEEDS, m, strict=True):
        scores = decomposition(y, np.column_stack([mlp, preds[:, 1]]), status, np.ones((1, len(y))))[0]
        delta = scores[0] - scores[1]
        row = dict(panel=panel, training_seed=seed, delta_between=delta[0], delta_within=delta[1],
                   delta_pooled=delta[2], within_share=delta[1]/delta[2])
        for pos, a in enumerate(masks):
            p5 = retrieval(genes[a], y[a], mlp[a], 5)["precision"]
            row["delta_precision5_" + ("common" if pos == 0 else "unlisted")] = p5-precision[pos, 1]
        sensitivity.append(row)
    return (ranking, primary, gains, sensitivity), audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    output = args.output
    output.mkdir(exist_ok=True)
    data = read_oof()
    files = [OOF, TEMPORAL, COMMON, HERE / "inputs.py", HERE / "rank_gain.py", HERE / "PROTOCOL.md",
             BIOLOGY / "results/status_scores.csv", BIOLOGY / "results/status_decomposition.csv"]
    audit = dict(seed=SEED, draws=DRAWS, python=platform.python_version(), numpy=np.__version__,
                 scipy=scipy.__version__, sha256={p.name: digest(p) for p in files})
    tables = {name: [] for name in ("retrieval", "precision5", "decomposition", "training_seed_check")}
    for panel, ix, y, ref in panels(data):
        rows, audit[panel] = evaluate(data, panel, ix, y, ref)
        for table, new in zip(tables.values(), rows, strict=True):
            table.extend(new)
        print(panel, audit[panel], flush=True)
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)
    write_json(output / "ranking_checks.json", audit)


if __name__ == "__main__":
    main()

