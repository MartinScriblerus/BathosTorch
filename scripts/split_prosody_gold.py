#!/usr/bin/env python3
"""Freeze the six annotated poems into train / in-domain / Addison splits.

Partition is by whole work. A line is never held out of its poem.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.prosody_review_store import (  # noqa: E402
    MANIFEST_PATH,
    build_manifest,
    corpus_path,
    load_corpus,
    write_json,
)


def main() -> None:
    src = corpus_path()
    records = load_corpus(src)
    manifest = build_manifest(records, source=str(src.relative_to(ROOT)))
    write_json(MANIFEST_PATH, manifest)
    print(f"wrote {MANIFEST_PATH}")
    for split, block in manifest["splits"].items():
        works = ", ".join(
            f"{name} ({info['records']})" for name, info in block["works"].items()
        )
        print(f"  {split}: {block['records']} records — {works}")


if __name__ == "__main__":
    main()
