#!/usr/bin/env python3
"""Generate a residue-chunked ESM-2 embedding at a chosen model scale.

Thin wrapper around ``03_embed_proteins.py``. The model is loaded from a local
directory of pinned files (so the frozen pooling code is reused unchanged) and
the wrapper records the Hugging Face repository and commit for the manifest.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def _load_embedder():
    path = Path(__file__).resolve().parent / "03_embed_proteins.py"
    spec = importlib.util.spec_from_file_location("embed_proteins_scale", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-stem", required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    module = _load_embedder()

    def local_snapshot(*, local_files_only: bool) -> Path:
        return args.model_dir.resolve(strict=True)

    module.MODEL_ID = args.model_id
    module.MODEL_REVISION = args.revision
    module.resolve_snapshot = local_snapshot

    namespace = argparse.Namespace(
        fasta=args.fasta,
        output_dir=args.output_dir,
        output_stem=args.output_stem,
        strategy="chunked",
        chunk_size=module.MAX_RESIDUES,
        overlap=module.DEFAULT_OVERLAP,
        batch_size=args.batch_size,
        device=args.device,
        local_files_only=True,
    )
    module.run_generation(namespace, argv=sys.argv)
    print(f"revision {args.revision}")


if __name__ == "__main__":
    main()
