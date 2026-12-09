"""Verify UniProt 2026_04 sources and retain unique exact-sequence ProtT5 matches."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import h5py
import numpy as np


RELEASE = "2026_04"
COLLECTION = "UP000005640_9606"


def file_hash(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, algorithm).hexdigest()


def verify_metalink(file: Path, receipt: Path, publisher_filename: str) -> dict:
    doc = ET.parse(receipt)
    namespace = {"m": "http://www.metalinker.org/"}
    if doc.findtext("m:version", namespaces=namespace) != RELEASE:
        raise ValueError(f"Unexpected UniProt release in {receipt}")
    record = doc.find(f".//m:file[@name='{publisher_filename}']", namespace)
    if record is None:
        raise ValueError(f"Missing publisher record for {publisher_filename}")
    size = int(record.findtext("m:size", namespaces=namespace))
    md5 = record.findtext(".//m:hash[@type='md5']", namespaces=namespace)
    if file.stat().st_size != size or file_hash(file, "md5") != md5:
        raise ValueError(f"Size or publisher MD5 mismatch: {file}")
    return {"official_filename": publisher_filename, "size": size, "md5": md5,
            "sha256": file_hash(file)}


def fasta_entries(lines):
    header = None
    parts = []
    for line in lines:
        line = line.strip()
        if line.startswith(">"):
            if header is not None:
                yield header, "".join(parts).upper()
            header = line[1:]
            parts = []
        elif line:
            if header is None:
                raise ValueError("Sequence precedes first FASTA header")
            parts.append(line)
    if header is not None:
        yield header, "".join(parts).upper()


def extract(root: Path, inputs: Path, out: Path) -> None:
    h5_path = inputs / "uniprot_2026_04_per-protein.h5"
    reference_fasta = inputs / f"{COLLECTION}.fasta.gz"
    verified_sources = {
        "embedding": verify_metalink(h5_path, inputs / "RELEASE.embedding.metalink", "per-protein.h5"),
        "reference_fasta": verify_metalink(
            reference_fasta, inputs / "RELEASE.fasta.metalink", reference_fasta.name
        ),
    }
    genes_path = root / "data/processed/genes.txt"
    fasta_path = root / "data/processed/gene_seqs.fa"
    genes = genes_path.read_text(encoding="utf-8").splitlines()
    benchmark = {}
    with fasta_path.open(encoding="ascii") as stream:
        for header, sequence in fasta_entries(stream):
            symbol, accession = header.split("|")
            if symbol in benchmark or not sequence or not accession:
                raise ValueError(f"Invalid benchmark FASTA entry: {header}")
            benchmark[symbol] = (accession, sequence)
    if len(genes) != len(benchmark) or set(genes) != benchmark.keys():
        raise ValueError("Benchmark FASTA and gene roster differ")
    benchmark_accessions = Counter(accession for accession, _ in benchmark.values())
    proteome_sequences = {}
    proteome_accessions = Counter()
    with gzip.open(reference_fasta, "rt", encoding="utf-8") as stream:
        for header, sequence in fasta_entries(stream):
            _, accession, _ = header.split()[0].split("|")
            if not accession or not sequence:
                raise ValueError(f"Invalid UniProt FASTA entry: {header}")
            proteome_sequences[accession] = sequence
            proteome_accessions[accession] += 1
    vectors = []
    rows = []
    hdf5_dtypes = Counter()
    with h5py.File(h5_path, "r") as embeddings:
        hdf5_accessions = len(embeddings)
        for gene in genes:
            accession, sequence = benchmark[gene]
            sequence_hash = hashlib.sha256(sequence.encode("ascii")).hexdigest()
            if benchmark_accessions[accession] != 1:
                status = "nonunique_benchmark_accession"
            elif proteome_accessions[accession] == 0:
                status = "absent_reference_accession"
            elif proteome_accessions[accession] != 1:
                status = "nonunique_reference_accession"
            elif proteome_sequences[accession] != sequence:
                status = "sequence_mismatch"
            elif accession not in embeddings:
                status = "absent_embedding_accession"
            else:
                specimen = embeddings[accession]
                if not isinstance(specimen, h5py.Dataset):
                    raise ValueError(f"Unexpected HDF5 record for {accession}")
                values = np.asarray(specimen, dtype=np.float32)
                if values.shape != (1024,) or not np.isfinite(values).all() or not np.any(values):
                    status = "invalid_embedding"
                else:
                    status = "included"
                    hdf5_dtypes[str(specimen.dtype)] += 1
                    vectors.append(values)
            rows.append((gene, accession, len(sequence), sequence_hash, status))

    selected = [row for row in rows if row[-1] == "included"]
    if not selected:
        raise ValueError("No genes satisfy the pre-fit inclusion rule")
    out.mkdir(exist_ok=False)
    with (out / "match_manifest.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("gene", "accession", "residues", "sequence_sha256", "status"))
        writer.writerows(rows)
    np.savez_compressed(out / "matched_prott5.npz",
                        gene=np.asarray([row[0] for row in selected]),
                        accession=np.asarray([row[1] for row in selected]),
                        sequence_sha256=np.asarray([row[3] for row in selected]),
                        matrix=np.stack(vectors))
    audit = {
        "uniprot_release": RELEASE,
        "proteome": COLLECTION,
        "embedding_model": "ProtT5-XL-U50",
        "verified_sources": verified_sources,
        "source_hdf5_accessions": hdf5_accessions,
        "source_fasta_accessions": len(proteome_accessions),
        "matched_hdf5_dtypes": dict(hdf5_dtypes),
        "fasta_sha256": file_hash(fasta_path),
        "gene_roster_sha256": file_hash(genes_path),
        "benchmark_genes": len(genes),
        "status_counts": dict(Counter(row[-1] for row in rows)),
        "matched_matrix_sha256": file_hash(out / "matched_prott5.npz"),
        "match_manifest_sha256": file_hash(out / "match_manifest.tsv"),
    }
    (out / "match_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    extract(args.root, args.inputs, args.out)

