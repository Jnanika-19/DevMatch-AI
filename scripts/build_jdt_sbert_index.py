#!/usr/bin/env python3
"""Build and atomically publish the versioned JDT related-bug SBERT index."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bugsim.jdt_related import (  # noqa: E402
    INDEX_ROOT,
    SOURCE_PATH,
    build_jdt_sbert_index,
)


def main() -> None:
    manifest = build_jdt_sbert_index(source_path=SOURCE_PATH, cache_dir=INDEX_ROOT)
    print(
        "Published JDT SBERT related-bug index "
        f"({manifest['row_count']} known-entry rows) at {INDEX_ROOT}"
    )


if __name__ == "__main__":
    main()
