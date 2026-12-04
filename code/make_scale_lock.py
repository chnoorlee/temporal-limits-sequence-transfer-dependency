#!/usr/bin/env python3
"""Create a diagnostic lock that binds one ESM-2 scale's embedding artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-lock", type=Path, required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--embedding", type=Path, required=True)
    parser.add_argument("--names", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    lock = json.loads(args.base_lock.read_text(encoding="utf-8"))
    protein = lock["locked_assets"]["protein_representation"]
    protein["repository"] = args.repository
    protein["model_revision"] = args.revision
    protein["pooling"] = (
        "inverse-coverage-weighted_residue_mean_across_deterministic_overlapping_windows"
    )
    protein["embedding_path"] = args.embedding.as_posix()
    protein["embedding_sha256"] = sha256(args.embedding)
    protein["names_path"] = args.names.as_posix()
    protein["names_sha256"] = sha256(args.names)
    protein["manifest_path"] = args.manifest.as_posix()
    protein["manifest_sha256"] = sha256(args.manifest)
    args.output.write_text(json.dumps(lock, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(args.output, protein["embedding_sha256"][:16])


if __name__ == "__main__":
    main()
