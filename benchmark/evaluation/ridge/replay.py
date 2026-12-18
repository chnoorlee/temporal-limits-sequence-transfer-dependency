"""Recompute point estimates, all draws and paired CIs from component losses."""
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PANELS = {"24Q4": 17765, "26Q3-258": 17067, "26Q3-183": 17489, "full": 17768}
DRAWS = 5000


def rows(name):
    with (HERE / name).open(newline="") as table:
        return list(csv.DictReader(table))


def check(actual, expected):
    a = np.asarray(actual, dtype=float)
    b = np.asarray(expected, dtype=float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Missing or nonfinite output")
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    return float(np.abs(a-b).max())


def interval(draws):
    return np.quantile(draws, [.025, .975])


def replay(panel, sums, scores, contrasts, draws):
    prefix = panel + "__"
    size = sums[prefix + "size"]
    n = PANELS[panel]
    if size.ndim != 1 or size.sum() != n or np.any(size < 1):
        raise ValueError("Invalid component counts")
    s = [r for r in scores if r["panel"] == panel]
    c = [r for r in contrasts if r["panel"] == panel]
    labels = [(r["scheme"], r["method"]) for r in s]
    if not c or not s or len(set(labels)) != len(labels):
        raise ValueError("Missing or repeated panel results")
    for row in s + c:
        if int(row["n"]) != n or int(row.get("components", len(size))) != len(size):
            raise ValueError("Invalid CSV counts")
    keys = [prefix + scheme + "__" + model for scheme, model in labels]
    refs = [prefix + scheme + "__ref" for scheme, _ in labels]
    columns = keys + sorted(set(refs))
    expected = {key for key in sums.files if key.startswith(prefix)}
    if expected != set(columns + [prefix + "size"]):
        raise ValueError("Inconsistent component loss columns")
    indices = [columns.index(key) for key in refs]
    losses = np.column_stack([sums[key] for key in columns])
    if not np.isfinite(losses).all() or (losses < 0).any():
        raise ValueError("Invalid component losses")
    totals = losses.sum(axis=0)
    points = 1 - totals[:len(s)] / totals[indices]
    # Resample multiplicities, keeping the same rows for all methods and references.
    rng = np.random.default_rng(260206)
    simulated = np.empty((DRAWS, len(s)))
    for start in range(0, DRAWS, 64):
        batch = min(64, DRAWS-start)
        ids = rng.integers(len(size), size=(batch, len(size)))
        counts = np.array([np.bincount(row, minlength=len(size)) for row in ids], dtype=float)
        aggregate = counts @ losses
        simulated[start:start+batch] = 1 - aggregate[:, :len(s)] / aggregate[:, indices]
    errors = []
    for j, row in enumerate(s):
        errors.append(check(simulated[:, j], draws[keys[j]]))
        errors.append(check([points[j], totals[j]/n, *interval(simulated[:, j])],
                            [row["r2"], row["mse"], row["lo"], row["hi"]]))
    for row in c:
        i, j = [labels.index((row["design_"+k], row["method_"+k])) for k in ("a", "b")]
        errors.append(check([points[i]-points[j], *interval(simulated[:, i]-simulated[:, j])],
                            [row["delta"], row["lo"], row["hi"]]))
    return dict(genes=n, components=len(size), scores=len(s), contrasts=len(c),
                max_abs_error=max(errors))


def main():
    report = {}
    with np.load(HERE / "component_sums.npz", allow_pickle=False) as sums:
        for prefix, panels in [("", list(PANELS)[:-1]), ("full_", ["full"])]:
            scores, contrasts = [rows(prefix+name+".csv") for name in ("scores", "contrasts")]
            with np.load(HERE / (prefix+"bootstrap.npz"), allow_pickle=False) as draws:
                if set(draws.files) != {"__".join((r["panel"], r["scheme"], r["method"]))
                                       for r in scores}:
                    raise ValueError("Draw labels disagree with score rows")
                if {r["panel"] for r in scores + contrasts} != set(panels):
                    raise ValueError("Unexpected roster")
                for panel in panels:
                    report[panel] = replay(panel, sums, scores, contrasts, draws)
    print(json.dumps(dict(draws=DRAWS, seed=260206, panels=report), indent=2))


if __name__ == "__main__":
    main()
