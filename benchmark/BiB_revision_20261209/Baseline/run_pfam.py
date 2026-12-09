"""Fit a Pfam profile-HMM annotation baseline on the archived 24Q4 cohort."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


RELEASE = "2026_04"
FILENAME = "UP000005640_9606.dat.gz"
METHOD = "pfam_presence_ridge"
ALPHAS = (0.1, 1.0, 10.0, 100.0)
SEEDS = (42, 43, 44)
MATCHED_GENES = 17_765
PFAM = re.compile(r"PF[0-9]{5}")


def digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def inputs(root: Path, prior: Path) -> dict[str, Path]:
    work = Path(__file__).resolve().parent
    return {
        "runner": Path(__file__).resolve(),
        "protocol": work / "PROTOCOL.md",
        "metalink": work / "RELEASE.metalink",
        "flatfile": work / FILENAME,
        "benchmark_fasta": root / "data/processed/gene_seqs.fa",
        "archive_predictions": prior / "prott5/run_01/predictions.npz",
        "archive_summary": prior / "prott5/run_01/summary.json",
        "archive_match_receipt": prior / "prott5/matched/match_audit.json",
        "archive_match_manifest": prior / "prott5/matched/match_manifest.tsv",
        "scoring_helper": prior / "supplemental_baselines/score_baselines.py",
    }


def lock_inputs(paths: dict[str, Path], lock: Path, create: bool) -> None:
    current = {name: {"filename": path.name, "sha256": digest(path)}
               for name, path in paths.items()}
    if create:
        with lock.open("x", encoding="utf-8") as stream:
            json.dump(current, stream, indent=2)
            stream.write("\n")
    elif json.loads(lock.read_text(encoding="utf-8")) != current:
        raise ValueError("Input or analysis code differs from the pre-fit lock")


def verify_source(path: Path, metalink: Path) -> dict:
    namespaces = {"m": "http://www.metalinker.org/"}
    release = ET.parse(metalink)
    if release.findtext("m:version", namespaces=namespaces) != RELEASE:
        raise ValueError("Unexpected UniProt release")
    record = release.find(f".//m:file[@name='{FILENAME}']", namespaces)
    if record is None:
        raise ValueError("Publisher flat file missing from release metadata")
    md5 = record.findtext("m:verification/m:hash[@type='md5']", namespaces=namespaces)
    size = int(record.findtext("m:size", namespaces=namespaces))
    if path.stat().st_size != size or digest(path, "md5") != md5:
        raise ValueError("Official source size or MD5 verification failed")
    return {"release": RELEASE, "filename": FILENAME, "md5": md5,
            "bytes": size, "sha256": digest(path)}


def benchmark_fasta(path: Path) -> dict[str, tuple[str, str]]:
    records = {}
    gene = accession = None
    parts = []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if line.startswith(">"):
                if gene is not None:
                    records[gene] = (accession, "".join(parts).upper())
                gene, accession = line[1:].strip().split("|")
                if gene in records:
                    raise ValueError(f"Benchmark repeats gene {gene}")
                parts = []
            elif line.strip():
                parts.append(line.strip())
    if gene is not None:
        records[gene] = (accession, "".join(parts).upper())
    return records


def references(path: Path) -> dict[str, tuple[str, tuple[str, ...], str]]:
    records = {}
    accession = None
    pfam_ids = set()
    sequence = []
    in_sequence = False
    entry_class = None
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("//"):
                if accession is None or not sequence or entry_class is None or accession in records:
                    raise ValueError(f"Invalid or repeated primary UniProt accession {accession}")
                records[accession] = ("".join(sequence).upper(), tuple(sorted(pfam_ids)), entry_class)
                accession = entry_class = None
                pfam_ids = set()
                sequence = []
                in_sequence = False
            elif in_sequence:
                sequence.append("".join(line.split()))
            elif line.startswith("ID   "):
                entry_class = line.split()[2].rstrip(";")
            elif line.startswith("AC   ") and accession is None:
                accession = line[5:].split(";", 1)[0]
            elif line.startswith("DR   Pfam;"):
                signature = line[5:].split(";")[1].strip()
                if PFAM.fullmatch(signature) is None:
                    raise ValueError(f"Invalid Pfam identifier: {signature}")
                pfam_ids.add(signature)
            elif line.startswith("SQ   "):
                in_sequence = True
    if accession is not None:
        raise ValueError("UniProt flat file ended inside a record")
    return records


def annotation_matrix(paths: dict[str, Path], genes: np.ndarray, output: Path):
    source = verify_source(paths["flatfile"], paths["metalink"])
    roster = benchmark_fasta(paths["benchmark_fasta"])
    protein = references(paths["flatfile"])
    audit = json.loads(paths["archive_match_receipt"].read_text(encoding="utf-8"))
    if (audit["fasta_sha256"] != digest(paths["benchmark_fasta"])
            or audit["match_manifest_sha256"] != digest(paths["archive_match_manifest"])):
        raise ValueError("The original cohort receipt does not reproduce")
    with paths["archive_match_manifest"].open(encoding="utf-8", newline="") as stream:
        matched = [row for row in csv.DictReader(stream, delimiter="\t")
                   if row["status"] == "included"]
    np.testing.assert_array_equal(genes, [row["gene"] for row in matched])
    accessions = Counter(accession for accession, _ in roster.values())
    gene_domains = []
    manifest = []
    for gene, previous in zip(genes, matched, strict=True):
        accession, sequence = roster[gene]
        if accession != previous["accession"] or accessions[accession] != 1 or accession not in protein:
            raise ValueError(f"Missing or ambiguous primary accession at {gene}")
        reference_sequence, domains, entry_class = protein[accession]
        sequence_sha = hashlib.sha256(sequence.encode("ascii")).hexdigest()
        if sequence != reference_sequence or sequence_sha != previous["sequence_sha256"]:
            raise ValueError(f"Official flat-file sequence differs at {gene}")
        gene_domains.append(domains)
        manifest.append((gene, accession, sequence_sha, entry_class, ";".join(domains)))
    vocabulary = sorted(set().union(*gene_domains))
    indices = {name: index for index, name in enumerate(vocabulary)}
    indptr = np.concatenate(([0], np.cumsum([len(domains) for domains in gene_domains])))
    columns = [indices[domain] for domains in gene_domains for domain in domains]
    matrix = csr_matrix((np.ones(len(columns)), columns, indptr),
                        shape=(len(genes), len(vocabulary)))
    with (output / "pfam_manifest.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("gene", "accession", "sequence_sha256", "uniprot_entry_class", "pfam_ids"))
        writer.writerows(manifest)
    return matrix, {
        "uniprot_source": source,
        "uniprot_source_records": len(protein),
        "matched_genes": len(genes),
        "match_manifest_sha256": digest(output / "pfam_manifest.tsv"),
        "matched_genes_with_pfam": int(np.count_nonzero(np.diff(matrix.indptr))),
        "matched_pfam_signatures": len(vocabulary),
        "matched_entry_class_counts": dict(Counter(row[3] for row in manifest)),
    }


def fit_grid(matrix: csr_matrix, y: np.ndarray, train: np.ndarray, query: np.ndarray,
             alphas: tuple[float, ...]) -> dict[float, np.ndarray]:
    scaler = StandardScaler(with_mean=False)
    features = scaler.fit_transform(matrix[train])
    test_features = scaler.transform(matrix[query])
    results = {}
    for alpha in alphas:
        head = Ridge(alpha=alpha, fit_intercept=True, solver="lsqr", tol=1e-10, max_iter=10_000)
        head.fit(features, y[train])
        if head.n_iter_ is None or int(head.n_iter_[0]) >= head.max_iter:
            raise ValueError(f"Sparse Ridge failed to converge at alpha {alpha}")
        values = head.predict(test_features)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite sparse Ridge predictions at alpha {alpha}")
        results[alpha] = values
    return results


def run(paths: dict[str, Path], out: Path, lock: Path) -> None:
    lock_inputs(paths, lock, create=False)
    previous_receipt = json.loads(paths["archive_summary"].read_text(encoding="utf-8"))
    if previous_receipt["prediction_sha256"] != digest(paths["archive_predictions"]):
        raise ValueError("Archived head prediction checksum differs")
    sys.path.insert(0, str(paths["scoring_helper"].parent))
    from score_baselines import BOOTSTRAP_SEED, N_DRAWS, metrics, pair_intervals

    with np.load(paths["archive_predictions"], allow_pickle=False) as archive:
        gene = archive["gene"]
        target = archive["target"]
        components = archive["component"]
        reference = archive["reference"]
        folds = archive["fold"]
        previous_predictions = archive["prediction"]
        original_methods = archive["method"].tolist()
        np.testing.assert_array_equal(archive["seed"], SEEDS)
    if gene.size != MATCHED_GENES or np.unique(gene).size != MATCHED_GENES:
        raise ValueError("Unexpected matched benchmark roster")
    matrix, audit = annotation_matrix(paths, gene, out)
    predictions = np.full(folds.shape, np.nan, dtype=np.float64)
    jobs = []
    for index, seed in enumerate(SEEDS):
        if set(folds[index]) != set(range(5)):
            raise ValueError("An original component fold is missing")
        for fold in range(5):
            test = folds[index] == fold
            validation = folds[index] == (fold + 1) % 5
            outer_train = ~test
            inner_train = ~(test | validation)
            if (np.intersect1d(components[test], components[outer_train]).size
                    or np.intersect1d(components[validation], components[inner_train]).size):
                raise ValueError("An original component intersects training and validation/test")
            np.testing.assert_allclose(reference[index, test], target[outer_train].mean(),
                                       rtol=0, atol=1e-12)
            inner_reference = float(target[inner_train].mean())
            candidates = fit_grid(matrix, target, inner_train, validation, ALPHAS)
            trace = {
                alpha: metrics(target[validation], pred, np.full(validation.sum(), inner_reference))
                for alpha, pred in candidates.items()
            }
            alpha = min(trace, key=lambda a: (-trace[a]["r2"], trace[a]["mse"], a))
            predictions[index, test] = fit_grid(matrix, target, outer_train, test, (alpha,))[alpha]
            seen = np.asarray(matrix[outer_train].sum(axis=0)).ravel() > 0
            test_shared = int(np.count_nonzero(np.diff(matrix[test][:, seen].indptr)))
            jobs.append({"split_seed": seed, "outer_fold": fold, "test_genes": int(test.sum()),
                         "test_genes_with_train_pfam": test_shared,
                         "selected_alpha": alpha, "validation_metrics": trace})
            print(f"Completed component seed {seed} fold {fold}: alpha {alpha}", flush=True)
    if not np.isfinite(predictions).all():
        raise ValueError("Held-out predictions are incomplete")
    lock_inputs(paths, lock, create=False)
    methods = original_methods + [METHOD]
    all_predictions = np.concatenate((previous_predictions, predictions[..., None]), axis=-1)
    pooled = all_predictions.mean(axis=0)
    pooled_reference = reference.mean(axis=0)
    consensus = {model: metrics(target, pooled[:, m], pooled_reference)
                 for m, model in enumerate(methods)}
    bootstrap = pair_intervals(np.square(pooled[None, :, :] - target[None, :, None]),
                               np.square(pooled_reference[None, :] - target[None, :]),
                               components)[:, 0]
    comparisons = {}
    for m, model in enumerate(original_methods):
        lo, hi = np.quantile(bootstrap[:, -1] - bootstrap[:, m], [0.025, 0.975])
        comparisons[model] = {"pfam_minus_comparator_delta_r2":
                              consensus[METHOD]["r2"] - consensus[model]["r2"],
                              "ci95_lower": float(lo), "ci95_upper": float(hi)}
    for model, score in previous_receipt["consensus"].items():
        for key in ("r2", "mse", "pearson"):
            np.testing.assert_allclose(consensus[model][key], score[key], rtol=0, atol=1e-13)

    artifact = out / "predictions.npz"
    np.savez_compressed(artifact, gene=gene, component=components, seed=SEEDS, target=target,
                        fold=folds, reference=reference, method=methods, prediction=all_predictions)
    result = {
        "release": "24Q4",
        "cell_models": previous_receipt["cell_models"],
        "components": int(np.unique(components).size),
        "annotation": audit,
        "consensus": consensus,
        "pfam_per_split_seed": {
            str(seed): metrics(target, predictions[i], reference[i])
            for i, seed in enumerate(SEEDS)
        },
        "comparisons": comparisons,
        "bootstrap": {"whole_component_draws": N_DRAWS, "seed": BOOTSTRAP_SEED},
        "jobs": jobs,
        "lock_sha256": digest(lock),
        "predictions_sha256": digest(artifact),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--prior-evidence", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--prepare-lock", action="store_true")
    stage.add_argument("--out", type=Path)
    args = parser.parse_args()
    files = inputs(args.project, args.prior_evidence)
    if args.prepare_lock:
        verify_source(files["flatfile"], files["metalink"])
        lock_inputs(files, args.lock, create=True)
    else:
        args.out.mkdir(exist_ok=False)
        run(files, args.out, args.lock)

