"""Score fixed fits across matched panels, retaining pairing within each panel."""
import csv
import json

import numpy as np

from fit import (ESM_MLP, HERE, MODELS, PANEL, PROT_MLP, SCHEMES, SEEDS, load_data, metrics,
                 require, sha, verify)
from score_baselines import BOOTSTRAP_SEED, N_DRAWS, pair_intervals


def write_csv(name, rows):
    with (HERE / name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def predictions(d):
    fits, choices = {}, []
    for name in MODELS:
        path = HERE / f"{name}.npz"
        trace = json.loads(path.with_suffix(".json").read_text())
        require(sha(path) == trace["prediction"] and len(trace["jobs"]) == 30, "receipt mismatch")
        with np.load(path) as q:
            for key in ("fold", "gene"):
                np.testing.assert_array_equal(q[key], d[key])
            for s, scheme in enumerate(SCHEMES):
                for grid in ("prediction", "original"):
                    label = name if grid == "prediction" else name + "_old"
                    fits[scheme, label] = q[grid][s]
                for k, seed in enumerate(SEEDS):
                    for f, alpha in enumerate(q["alpha"][s, k]):
                        rec = trace["jobs"][15*s + 5*k + f]
                        require((rec["scheme"], rec["seed"], rec["held_out"], rec["alpha"])
                                == (scheme, seed, [f], alpha), "trace coordinates")
                        choices.append(dict(method=name, scheme=scheme, seed=seed, fold=f,
                                            alpha=alpha, old=rec["original_alpha"],
                                            at_upper=rec["at_upper"], at_lower=rec["at_lower"],
                                            r2=rec["candidates"][str(alpha)]["r2"],
                                            old_r2=rec["candidates"][str(rec["original_alpha"])]["r2"]))
    with np.load(PROT_MLP) as q, np.load(ESM_MLP) as e:
        np.testing.assert_array_equal(e["prott5"], q["cube"][0])
        np.testing.assert_array_equal(q["method"], ["prott5_mlp"])
        np.testing.assert_array_equal(d["method"], ["prott5_ridge", "prott5_weighted_knn"])
        for s, scheme in enumerate(SCHEMES):
            fits[scheme, "prott5_mlp"] = q["cube"][s].mean(axis=1)
            fits[scheme, "prott5_knn"] = d["prediction"][s, :, :, 1]
        fits["component", "esm2_650m_mlp"] = e["esm650"].mean(axis=1)
    for values in fits.values():
        require(values.shape == (3, 17765) and np.isfinite(values).all(), "incomplete predictions")
    return fits, choices


def panels(d, fits):
    yield "24Q4", np.arange(17765), d["target"], SCHEMES
    index = {g: i for i, g in enumerate(d["gene"])}
    with np.load(PANEL) as late:
        for size, n in ((258, 17067), (183, 17489)):
            ix = np.array([index[g] for g in late[f"gene_{size}"]])
            y = late[f"observed_mean_{size}"]
            require(len(ix) == len(np.unique(ix)) == n and np.isfinite(y).all(), "panel roster")
            np.testing.assert_array_equal(d["component"][ix], late[f"component_{size}"])
            for key, x in [("reference", d["reference"][0]),
                           ("prott5_ridge", fits["component", "prott5_old"]),
                           ("prott5_decomp_mean_only", fits["component", "prott5_mlp"])]:
                np.testing.assert_allclose(late[f"{key}_{size}"], x.mean(axis=0)[ix], rtol=0, atol=1e-7)
            yield f"26Q3-{size}", ix, y, ["component"]


def ci(x):
    return dict(lo=np.quantile(x, .025), hi=np.quantile(x, .975))


def main():
    verify()
    require((N_DRAWS, BOOTSTRAP_SEED) == (5000, 260206), "resampling settings")
    d = load_data()
    fits, choices = predictions(d)
    table, single, comparisons, numeric = [], [], [], {}
    for panel, ix, y, schemes in panels(d, fits):
        ids = [k for k in fits if k[0] in schemes]
        preds = np.stack([fits[k][:, ix] for k in ids], axis=-1)
        refs = np.stack([d["reference"][SCHEMES.index(k[0])][:, ix] for k in ids], axis=-1)
        component = d["component"][ix]
        aggregate, reference = preds.mean(axis=0), refs.mean(axis=0)
        # A single vector of resampled component indices applies to every prediction and its
        # corresponding training-only reference, including comparisons across split schemes.
        draws = pair_intervals(np.square(aggregate - y[:, None]).T[:, :, None],
                               np.square(reference - y[:, None]).T, component)[:, :, 0]
        r2 = {}
        for j, (scheme, method) in enumerate(ids):
            row = dict(panel=panel, scheme=scheme, method=method, components=len(np.unique(component)))
            for t, seed in enumerate(SEEDS):
                single.append(dict(**row, seed=seed, **metrics(y, preds[t, :, j], refs[t, :, j])))
            row.update(metrics(y, aggregate[:, j], reference[:, j]))
            r2[scheme, method] = row["r2"]
            table.append(dict(**row, **ci(draws[:, j])))
            numeric[f"{panel}__{scheme}__{method}"] = draws[:, j]

        def compare(a, b):
            diff = draws[:, ids.index(a)] - draws[:, ids.index(b)]
            comparisons.append(dict(panel=panel, design_a=a[0], method_a=a[1], design_b=b[0],
                                    method_b=b[1], n=len(y), delta=r2[a]-r2[b], **ci(diff)))

        for scheme in schemes:
            pairs = [(m, m + "_old") for m in MODELS]
            pairs.extend([("prott5_mlp", "prott5"), ("prott5_mlp", "prott5_old"),
                          ("prott5_mlp", "prott5_knn"), ("prott5_knn", "prott5"),
                          ("prott5", "esm2_650m"), ("prott5", "pfam_presence"),
                          ("prott5", "dipeptide_aac_length"), ("esm2_8m", "dipeptide_aac_length"),
                          ("esm2_650m", "dipeptide_aac_length"), ("esm2_650m", "pfam_presence"),
                          ("esm2_35m", "esm2_8m"), ("esm2_150m", "esm2_35m"),
                          ("esm2_650m", "esm2_150m")])
            if scheme == "component":
                pairs.extend([("esm2_650m_mlp", "esm2_650m"), ("prott5_mlp", "esm2_650m_mlp")])
            for a, b in pairs:
                compare((scheme, a), (scheme, b))
        if "random" in schemes:
            for scheme, method in ids:
                if scheme == "random":
                    compare(("random", method), ("component", method))
        print(panel, len(y), {k: round(v, 6) for k, v in r2.items()}, flush=True)
    write_csv("scores.csv", table)
    write_csv("by_seed.csv", single)
    write_csv("contrasts.csv", comparisons)
    write_csv("alpha.csv", choices)
    with (HERE / "bootstrap.npz").open("xb") as f:
        np.savez_compressed(f, **numeric)


if __name__ == "__main__":
    main()
