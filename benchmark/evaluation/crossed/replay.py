"""Recompute metrics and paired intervals using anonymous summary statistics only."""
import csv
from pathlib import Path
import numpy as np

CASES = ["A", "pure", "seen", "B", "C"]
ENC = ["prot", "esm"]
OUT = Path("results")


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregates(z):
    """Represent each statistic as a ratio of two sums over sequence components."""
    comp = z["component"]
    groups, inverse = np.unique(comp, return_inverse=True)
    n = len(comp)
    assert n == 17765 and len(groups) == 11574
    sst, sse, r = z["sst"], z["sse"], z["r"]
    assert sst.shape == sse.shape == (n, 5) and z["rank"].shape == (n, 3, 4)
    one = np.ones(n)
    den, num = sst.sum(1), (sst-sse).sum(1)
    vals = {"r2": (num, den), "r": (np.nan_to_num(r), np.isfinite(r)),
            "positive": (num > 0, one)}
    for q in range(5):
        for key in ("obs", "other"):
            mask = z[key] == q
            if mask.ndim == 1:
                mask = mask[:, None]
            vals[f"{key}_q{q+1}"] = (((sst-sse)*mask).sum(1), (sst*mask).sum(1))
    for j, pct in enumerate((1, 5, 10)):
        expected, fitted, shuffle, lineage = z["rank"][:, j, :].T
        for name, a in (("random",expected), ("fitted",fitted), ("shuffle",shuffle),
                        ("lineage",lineage), ("vs_random",fitted-expected),
                        ("vs_shuffle",fitted-shuffle), ("vs_lineage",fitted-lineage)):
            vals[f"{name}_{pct}"] = (a, one)
    a = np.column_stack([v for pair in vals.values() for v in pair])
    sums = np.zeros((len(groups), a.shape[1]))
    np.add.at(sums, inverse, a)
    return list(vals), sums, num / den


def intervals(sums):
    def ratios(a):
        return a[..., ::2] / a[..., 1::2]
    point = ratios(sums.sum(0))
    rng = np.random.default_rng(20261220)
    n = len(sums)
    boot = []
    for _ in range(50):
        counts = np.stack([np.bincount(row, minlength=n) for row in rng.integers(n, size=(100,n))])
        boot.append(ratios(counts @ sums))
    draws = np.vstack(boot)
    assert np.isfinite(draws).all()
    return point, draws


def report(snapshots):
    scores, changes = [], []
    def rows(case, emb, point, draws):
        for key, est, (lo, hi) in zip(keys, point, np.quantile(draws, [.025,.975], axis=0).T, strict=True):
            yield dict(case=case, encoder=emb, metric=key, estimate=est, low=lo, high=hi)
    for emb in ENC:
        results = {}
        for case in CASES:
            keys, sums = snapshots[(case,emb)]
            point, draws = intervals(sums)
            scores.extend(rows(case, emb, point, draws))
            results[case] = point, draws
        p, b = results["A"]
        for other in ("pure", "seen"):
            q, d = results[other]
            changes.extend(rows(other+"-A", emb, q-p, d-b))
    write(OUT/"metrics.csv", scores)
    write(OUT/"paired.csv", changes)


def main():
    snapshots, descriptions = {}, []
    ref = None
    cache = OUT/"component_sums.npz"
    if (OUT/"A"/"prot.npz").exists():
        packed = {}
        for case in CASES:
            for emb in ENC:
                with np.load(OUT/case/(emb+".npz")) as z:
                    if ref is None:
                        ref = z["component"]
                    np.testing.assert_array_equal(ref, z["component"])
                    keys, sums, gene_r2 = aggregates(z)
                    assert np.isfinite(gene_r2).all()
                    snapshots[(case,emb)] = keys,sums
                    packed[case+emb] = sums
                    descriptions.append(dict(case=case,encoder=emb,genes=len(gene_r2),
                         positive=np.count_nonzero(gene_r2>0),median=np.median(gene_r2)))
        write(OUT/"distribution.csv", descriptions)
        np.savez_compressed(cache, keys=keys, **packed)
    else:
        with np.load(cache) as z:
            for case in CASES:
                for emb in ENC:
                    snapshots[(case,emb)] = list(z["keys"]), z[case+emb]
    report(snapshots)


if __name__ == "__main__":
    main()
