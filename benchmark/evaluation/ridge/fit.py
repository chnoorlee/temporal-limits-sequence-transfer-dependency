"""Retrospective ridge extension on the matched, previously released benchmark."""
import argparse
import csv
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.sparse import csr_matrix
import sklearn


BENCH = Path(os.environ["BENCHMARK"]).resolve()
RUNTIME = Path(os.environ["RUNTIME"]).resolve()
DATA = RUNTIME / "data/processed"
PROT = RUNTIME / "supplemental_prott5/matched/matched_prott5.npz"
BASE = BENCH / "BiB_revision_20261206/Evidence/supplemental_baselines"
PFAM = BENCH / "BiB_revision_20261209/Baseline"
HEADS = BENCH / "BiB_revision_20261211/heads"
SIMPLE = HEADS / "simple_oof.npz"
HIST = PFAM / "run_02/predictions.npz"
SCALES = BENCH / "scale_ridge/results/predictions.npz"
PANEL = BENCH / "BiB_revision_20261209/Neural/Temporal/panel_predictions.npz"
PROT_MLP = HEADS / "neural_oof.npz"
ESM_MLP = HEADS / "esm650/oof_predictions.npz"
STEMS = {"esm2_8m": "t6_8M", "esm2_35m": "t12_35M", "esm2_150m": "t30_150M",
         "esm2_650m": "t33_650M"}
MODELS = ["prott5", *STEMS, "aac_length", "dipeptide_aac_length", "pfam_presence"]
HERE = Path(__file__).resolve().parent
LOCK = HERE / "inputs.json"
SEEDS = [42, 43, 44]
SCHEMES = ["component", "random"]
OLD = (0.1, 1., 10., 100.)
sys.path[:0] = [str(BASE), str(PFAM)]
import run_baselines as dense
import run_pfam as sparse
from score_baselines import metrics


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def write_json(path, obj):
    with path.open("x") as dest:
        json.dump(obj, dest, indent=2, allow_nan=False)
        dest.write("\n")


def verify(create=False):
    plan = (HERE / "PLAN.sha256").read_text().split()[0]
    require(sha(HERE / "PLAN.md") == plan, "protocol has changed")
    features = [PROT, DATA / "genes.txt", DATA / "gene_seqs.fa"]
    for stem in STEMS.values():
        features.extend(DATA / f"esm2_{stem}_residue_chunked{suffix}"
                        for suffix in (".npy", ".names.txt"))
    deps = [BASE / "run_baselines.py", BASE / "score_baselines.py", PFAM / "run_pfam.py",
            PFAM / "run_02/pfam_manifest.tsv", SIMPLE, SCALES, HIST, PROT_MLP, ESM_MLP, PANEL]
    hashes = {"benchmark/" + str(p.relative_to(BENCH)): sha(p) for p in deps}
    hashes.update({"runtime/" + str(p.relative_to(RUNTIME)): sha(p) for p in features})
    hashes.update({"fit.py": sha(Path(__file__)), "PLAN.md": plan})
    if create:
        write_json(LOCK, hashes)
        write_json(HERE / "versions.json", dict(python=platform.python_version(), numpy=np.__version__,
                                               scipy=scipy.__version__, sklearn=sklearn.__version__))
    else:
        require(json.loads(LOCK.read_text()) == hashes, "different inputs or script")


def load_data():
    with np.load(SIMPLE) as data:
        d = dict(data)
    np.testing.assert_array_equal(d["split"], SEEDS)
    np.testing.assert_array_equal(d["scheme"], SCHEMES)
    require(d["fold"].shape == (2, 3, 17765) and len(np.unique(d["gene"])) == 17765 and
            len(np.unique(d["component"])) == 11574 and np.isfinite(d["target"]).all(),
            "matched cohort")
    for a, path in enumerate((HIST, SCALES, PROT_MLP, ESM_MLP)):
        with np.load(path) as archive:
            for k in ("gene", "target", "component"):
                np.testing.assert_array_equal(archive[k], d[k])
            for k in ("fold", "reference"):
                expected = d[k] if a == 2 else d[k][0]
                np.testing.assert_allclose(archive[k], expected, atol=1e-12, rtol=0)
    return d


def matrix_for(name, genes):
    if name == "pfam_presence":
        with (PFAM / "run_02/pfam_manifest.tsv").open() as fh:
            records = list(csv.DictReader(fh, delimiter="\t"))
        np.testing.assert_array_equal([r["gene"] for r in records], genes)
        domains = [[s for s in r["pfam_ids"].split(";") if s] for r in records]
        col = {k: i for i, k in enumerate(sorted({s for row in domains for s in row}))}
        indices = [col[s] for row in domains for s in row]
        offsets = np.cumsum([0] + list(map(len, domains)))
        return csr_matrix((np.ones(len(indices)), indices, offsets), shape=(len(genes), len(col)))
    if name == "prott5":
        with np.load(PROT) as a:
            np.testing.assert_array_equal(a["gene"], genes)
            x = a["matrix"]
    else:
        full = dense.read_names(DATA / "genes.txt")
        keep = np.isin(full, genes)
        np.testing.assert_array_equal(np.array(full)[keep], genes)
        if name.endswith("length"):
            aac, di = dense.sequence_features(dense.read_fasta(DATA / "gene_seqs.fa"), full)
            return (aac if name == "aac_length" else di)[keep]
        stem = DATA / f"esm2_{STEMS[name]}_residue_chunked"
        np.testing.assert_array_equal(dense.read_names(stem.with_suffix(".names.txt")), full)
        x = np.load(stem.with_suffix(".npy"), mmap_mode="r")[keep]
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1)
    require(np.isfinite(norms).all() and (norms > 0).all(), "invalid representation")
    return x / norms[:, None]


def fit_pair(name, x, y, comp, folds, test_folds, grouped):
    """Inner validation, then refit each distinct selected penalty just once."""
    valid_fold = (test_folds[0] + 1) % 5 if len(test_folds) == 1 else (
        sorted(set(range(5)) - set(test_folds))[sum(test_folds) % 3])
    test = np.isin(folds, test_folds)
    valid = folds == valid_fold
    train = ~(test | valid)
    require(train.any() and test.any() and valid.any(), "empty fold")
    if grouped:
        for a, b in ((~test, test), (train, valid)):
            require(not np.intersect1d(comp[a], comp[b]).size, "component overlap")
    pfam = name == "pfam_presence"
    fit = sparse.fit_grid if pfam else dense.ridge_predictions
    val_ref = np.full(valid.sum(), y[train].mean())
    grid = OLD + tuple(10**(j/4) for j in range(9, 25))
    scores = {}

    def key(a):
        return (-scores[a]["r2"], scores[a]["mse"], a if pfam else json.dumps({"alpha": a}))

    for limit in range(6, 11):
        for alpha, pred in fit(x, y, train, valid, grid).items():
            scores[alpha] = metrics(y[valid], pred, val_ref)
            require(np.isfinite(scores[alpha]["r2"]), "invalid validation score")
        winner = min(scores, key=key)
        if winner != max(scores):
            break
        grid = tuple(10**(limit + j/4) for j in range(1, 5))
    old = min(OLD, key=key)
    predictions = fit(x, y, ~test, test, tuple(sorted({old, winner})))
    trace = dict(held_out=test_folds, validation=valid_fold, sizes=[int(m.sum()) for m in
                 (train, valid, ~test, test)], alpha=winner, original_alpha=old,
                 at_upper=winner == max(scores), at_lower=winner == min(scores), candidates=scores)
    return test, predictions[winner], predictions[old], trace


def compare_prior(name, d, original):
    if name == "aac_length":
        return {}
    if name == "prott5":
        np.testing.assert_array_equal(d["method"][0], "prott5_ridge")
        expected = d["prediction"][:, :, :, 0]
    else:
        with np.load(SCALES if name in STEMS else HIST) as q:
            k = list(q["method"]).index(name + "_ridge")
            expected = q["prediction"][None, :, :, k]
    np.testing.assert_allclose(original[:len(expected)], expected, rtol=0, atol=1e-7)
    return {SCHEMES[i]: float(np.max(np.abs(original[i] - e))) for i, e in enumerate(expected)}


def main(name):
    verify()
    d = load_data()
    genes, y, comp, folds = (d[k] for k in ("gene", "target", "component", "fold"))
    calibration = name == "prott5_inner"
    method = "prott5" if calibration else name
    x = matrix_for(method, genes)
    records = []
    if calibration:
        inner = np.full((3, 5, len(y)), np.nan)
        for split, ids in enumerate(folds[0]):
            for i, j in combinations(range(5), 2):
                test, preds, _, trace = fit_pair(method, x, y, comp, ids, [i, j], True)
                inner[split, i, ids == j] = preds[ids[test] == j]
                inner[split, j, ids == i] = preds[ids[test] == i]
                records.append(dict(seed=SEEDS[split], **trace))
            np.testing.assert_array_equal(np.isfinite(inner[split]), ids != np.arange(5)[:, None])
        result = dict(gene=genes, fold=folds[0], inner=inner)
        replay = {}
    else:
        pred = np.full(folds.shape, np.nan)
        original = np.full(folds.shape, np.nan)
        alpha = np.full((2, 3, 5), np.nan)
        for s, scheme in enumerate(SCHEMES):
            for split, ids in enumerate(folds[s]):
                for k in range(5):
                    te, p, old, trace = fit_pair(method, x, y, comp, ids, [k], s == 0)
                    np.testing.assert_allclose(d["reference"][s, split, te], y[~te].mean(),
                                               rtol=0, atol=1e-12)
                    pred[s, split, te] = p
                    original[s, split, te] = old
                    alpha[s, split, k] = trace["alpha"]
                    records.append(dict(scheme=scheme, seed=SEEDS[split], **trace))
                print(method, scheme, SEEDS[split], alpha[s, split], flush=True)
        require(np.isfinite(pred).all() and np.isfinite(original).all(), "incomplete predictions")
        replay = compare_prior(name, d, original)
        result = dict(prediction=pred, original=original, alpha=alpha, fold=folds, gene=genes)
    verify()
    flat = HERE / f"{name}.npz"
    with flat.open("xb") as f:
        np.savez_compressed(f, **result)
    write_json(HERE / f"{name}.json", dict(replay_max_abs=replay, jobs=records, prediction=sha(flat)))
    if name == "prott5":
        dest = HERE / "prott5_expanded.npz"
        tmp = dest.with_suffix(".part")
        with tmp.open("xb") as f:
            np.savez_compressed(f, gene=genes, fold=folds[0], prediction=pred[0], alpha=alpha[0])
        tmp.replace(dest)
    print("Completed", name, replay, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=[*MODELS, "prott5_inner", "lock"])
    args = parser.parse_args()
    if args.name == "lock":
        verify(create=True)
    else:
        main(args.name)
