"""Validate the fixed benchmark inputs for the retrieval and calibration diagnostics."""
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("BENCHMARK", HERE.parent / "benchmark")).resolve()
NEURAL = ROOT / "BiB_revision_20261209/Neural"
BIOLOGY = ROOT / "BiB_revision_20261211/biology"
COMMON = Path(os.getenv("COMMON", HERE / "common_24Q4.csv"))
OOF = NEURAL / "run/oof_predictions.npz"
TEMPORAL = NEURAL / "Temporal/panel_predictions.npz"
MLP, RIDGE = "prott5_decomp_mean_only", "prott5_ridge"
SEEDS = [42, 43, 44]
LABELS = ("common essential", "unlisted")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def read_oof():
    require(digest(OOF) == "82b3829ef3ddffd3d06c4cd76cd6bb240659468f2428c7216e0b4e5267140556", "OOF SHA-256")
    with np.load(OOF) as archive:
        data = dict(archive)
    for key in ("split_seed", "training_seed"):
        np.testing.assert_array_equal(data[key], SEEDS)
    n = len(data["gene"])
    require(n == 17765 == len(np.unique(data["gene"])), "24Q4 universe")
    require(data[MLP].shape == (3, 3, n) and data[RIDGE].shape == (3, n), "prediction shapes")
    for folds, ref in zip(data["fold"], data["reference"], strict=True):
        require(set(folds) == set(range(5)), "outer partition")
        for f in range(5):
            sel = folds == f
            require(not np.intersect1d(data["component"][sel], data["component"][~sel]).size, "overlap")
            np.testing.assert_allclose(ref[sel], data["target"][~sel].mean(), rtol=0, atol=1e-12)
    return data


def panels(data):
    require(digest(TEMPORAL) == "28afa753e81959195126fd32cb9e50cbed536c229fa9cfc4282c00f530ec1702", "temporal SHA-256")
    lookup = {k: i for i, k in enumerate(data["gene"])}
    means = [data[MLP].mean(axis=(0, 1)), data[RIDGE].mean(axis=0)]
    for x in [*means, data["target"]]:
        require(np.isfinite(x).all(), "non-finite development value")
    yield "24Q4", np.arange(len(lookup)), data["target"], data["reference"].mean(axis=0)
    with np.load(TEMPORAL) as late:
        for size, n in ((258, 17067), (183, 17489)):
            genes = late[f"gene_{size}"]
            require(len(set(genes)) == len(genes) == n, "later universe")
            ix = np.array([lookup[g] for g in genes])
            np.testing.assert_array_equal(late[f"component_{size}"], data["component"][ix])
            for key, x in zip((MLP, RIDGE, "reference"), [*means, data["reference"].mean(axis=0)], strict=True):
                np.testing.assert_allclose(late[f"{key}_{size}"], x[ix], atol=1e-12, rtol=0)
            y = late[f"observed_mean_{size}"]
            require(np.isfinite(y).all(), "non-finite later outcome")
            yield f"26Q3-{size}", ix, y, late[f"reference_{size}"]


def statuses(genes):
    require(digest(COMMON) == "0352de5335ae3bf72250dd136d1b0df87a6b72f653df34c2560cce17c0e7d928", "common essential SHA-256")
    with COMMON.open(encoding="utf-8-sig", newline="") as src:
        rows = csv.reader(src)
        next(rows)
        ids = [re.fullmatch(r"(.+) \((\d+)\)", r[0]).groups() for r in rows]
    symbols, entrez = zip(*ids)
    require(len(ids) == len(set(symbols)) == len(set(entrez)) == 1523, "status mapping")
    return np.isin(genes, symbols)


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

