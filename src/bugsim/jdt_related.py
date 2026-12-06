"""JDT-only SBERT retrieval for semantically related historical bug reports."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Callable

import numpy as np
import pandas as pd

from src.bugsim.sbert_similarity import (
    EMBEDDING_DIM,
    MODEL_NAME,
    _bug_text,
    cosine_similarity_matrix,
    embed_bug,
    embed_texts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_ROOT / "data" / "processed" / "jdt_known_entry_train.csv"
INDEX_ROOT = PROJECT_ROOT / "data" / "processed" / "jdt_sbert_related" / "v1"
INDEX_VERSION = 1
TEXT_FORMAT = "title-description-component-v1"
COMPONENT_CONTEXT_BOOST = 0.05
_REQUIRED_SOURCE_COLUMNS = {
    "bug_id",
    "title",
    "description",
    "product",
    "component",
    "created_at",
    "assignment_time",
    "label_type",
}
_METADATA_COLUMNS = [
    "bug_id",
    "title",
    "description",
    "product",
    "component",
    "created_at",
    "assignment_time",
]


class JdtRelatedIndexUnavailable(RuntimeError):
    """Raised when a complete, current JDT related-bug index is unavailable."""


class JdtRelatedIndexStale(JdtRelatedIndexUnavailable):
    """Raised when the built JDT index does not match its source or format."""


@dataclass(frozen=True)
class JdtRelatedIndex:
    embeddings: np.ndarray
    metadata: pd.DataFrame
    manifest: dict
    generation: str


_INDEX_CACHE: dict[tuple[str, str], tuple[str, str, JdtRelatedIndex]] = {}
_INDEX_LOCK = RLock()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_fingerprint(path: Path) -> str:
    if not path.is_file():
        raise JdtRelatedIndexUnavailable(
            f"JDT training corpus is missing at {path}. Restore the verified "
            "jdt_known_entry_train.csv file before building the related-bug index."
        )
    return _file_sha256(path)


def _read_known_jdt_history(source_path: Path) -> pd.DataFrame:
    if not source_path.is_file():
        raise JdtRelatedIndexUnavailable(
            f"JDT training corpus is missing at {source_path}. Restore the verified "
            "jdt_known_entry_train.csv file before building the related-bug index."
        )
    try:
        source = pd.read_csv(source_path, keep_default_na=False, dtype={"bug_id": "string"})
    except (OSError, pd.errors.ParserError, UnicodeError) as error:
        raise ValueError(f"Could not read the JDT training corpus: {type(error).__name__}.") from error

    missing = _REQUIRED_SOURCE_COLUMNS - set(source.columns)
    if missing:
        raise ValueError(f"JDT training corpus is missing columns: {sorted(missing)}.")

    history = source.loc[
        source["label_type"].astype(str).str.strip().eq("known_entry")
        & source["product"].astype(str).str.strip().str.casefold().eq("jdt")
    ].copy()
    if history.empty:
        raise ValueError("JDT training corpus contains no known_entry rows.")

    for column in ("bug_id", "title", "description", "component"):
        history[column] = history[column].fillna("").astype(str).str.strip()
    if history["bug_id"].eq("").any():
        raise ValueError("JDT known_entry history contains an empty bug ID.")
    if history["bug_id"].duplicated().any():
        raise ValueError("JDT known_entry history contains duplicate bug IDs.")

    created = pd.to_datetime(history["created_at"], utc=True, errors="coerce")
    assigned = pd.to_datetime(history["assignment_time"], utc=True, errors="coerce")
    if created.isna().any() or assigned.isna().any():
        raise ValueError(
            "Every JDT known_entry row must have valid creation and assignment timestamps."
        )
    if (assigned < created).any():
        raise ValueError("A JDT assignment timestamp predates its bug creation timestamp.")
    history["created_at"] = created.map(lambda value: value.isoformat())
    history["assignment_time"] = assigned.map(lambda value: value.isoformat())
    return history[_METADATA_COLUMNS].reset_index(drop=True)


def _validate_embeddings(embeddings: object, row_count: int) -> np.ndarray:
    vectors = np.asarray(embeddings, dtype=np.float32)
    expected_shape = (row_count, EMBEDDING_DIM)
    if vectors.shape != expected_shape:
        raise ValueError(
            f"Embedding service returned shape {vectors.shape}; expected {expected_shape}."
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Embedding service returned non-finite values.")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Embedding service must return normalized 384-dimensional vectors.")
    return vectors


def build_jdt_sbert_index(
    *,
    source_path: str | Path = SOURCE_PATH,
    cache_dir: str | Path = INDEX_ROOT,
    text_embedder: Callable[[list[str]], object] | None = None,
) -> dict:
    """Build and atomically publish a versioned JDT index.

    Each build receives a unique immutable generation directory. The active
    generation changes only when its fully written ``CURRENT`` pointer is
    atomically replaced, so interrupted builds cannot appear complete.
    """
    source = Path(source_path).resolve()
    root = Path(cache_dir).resolve()
    corpus_fingerprint = _source_fingerprint(source)
    history = _read_known_jdt_history(source)
    if _source_fingerprint(source) != corpus_fingerprint:
        raise JdtRelatedIndexStale(
            "The JDT corpus changed while it was being read; run the build again."
        )
    texts = [
        _bug_text(row.title, row.description, row.component)
        for row in history.itertuples(index=False)
    ]
    embed = text_embedder or embed_texts
    embeddings = _validate_embeddings(embed(texts), len(history))

    generations = root / "generations"
    generations.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".building-", dir=generations))
    pointer_stage: Path | None = None
    try:
        embeddings_path = stage / "embeddings.npy"
        metadata_path = stage / "metadata.parquet"
        np.save(embeddings_path, embeddings, allow_pickle=False)
        history.to_parquet(metadata_path, index=False)
        manifest = {
            "index_version": INDEX_VERSION,
            "model_name": MODEL_NAME,
            "embedding_dimensions": EMBEDDING_DIM,
            "corpus_fingerprint": corpus_fingerprint,
            "text_format": TEXT_FORMAT,
            "row_count": len(history),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "embeddings_sha256": _file_sha256(embeddings_path),
            "metadata_sha256": _file_sha256(metadata_path),
        }
        manifest_path = stage / "manifest.json"
        with manifest_path.open("w", encoding="utf-8", newline="\n") as output:
            json.dump(manifest, output, sort_keys=True, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())

        if _source_fingerprint(source) != corpus_fingerprint:
            raise JdtRelatedIndexStale(
                "The JDT corpus changed while the index was being built; run the build again."
            )

        generation = f"{corpus_fingerprint[:16]}-{uuid.uuid4().hex}"
        published_generation = generations / generation
        os.replace(stage, published_generation)

        root.mkdir(parents=True, exist_ok=True)
        pointer_stage = root / f".CURRENT-{uuid.uuid4().hex}.tmp"
        with pointer_stage.open("w", encoding="ascii", newline="\n") as output:
            output.write(generation + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(pointer_stage, root / "CURRENT")
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        if pointer_stage is not None and pointer_stage.exists():
            pointer_stage.unlink()
        raise

    with _INDEX_LOCK:
        _INDEX_CACHE.pop((str(root), str(source)), None)
    return manifest


def _load_generation(
    generation: str,
    *,
    root: Path,
    source_fingerprint: str,
) -> JdtRelatedIndex:
    if not re.fullmatch(r"[a-f0-9]{16}-[a-f0-9]{32}", generation):
        raise JdtRelatedIndexUnavailable("The JDT related-bug index pointer is invalid.")
    generation_path = root / "generations" / generation
    if not generation_path.is_dir():
        raise JdtRelatedIndexUnavailable(
            "The active JDT related-bug index is incomplete. Run "
            "scripts/build_jdt_sbert_index.py to build it."
        )

    manifest_path = generation_path / "manifest.json"
    embeddings_path = generation_path / "embeddings.npy"
    metadata_path = generation_path / "metadata.parquet"
    try:
        with manifest_path.open("r", encoding="utf-8") as source:
            manifest = json.load(source)
    except (OSError, json.JSONDecodeError) as error:
        raise JdtRelatedIndexUnavailable(
            "The active JDT related-bug index manifest is missing or invalid."
        ) from error

    expected_manifest = {
        "index_version": INDEX_VERSION,
        "model_name": MODEL_NAME,
        "embedding_dimensions": EMBEDDING_DIM,
        "text_format": TEXT_FORMAT,
    }
    if any(manifest.get(key) != value for key, value in expected_manifest.items()):
        raise JdtRelatedIndexStale(
            "The JDT related-bug index uses an incompatible model or format. "
            "Run scripts/build_jdt_sbert_index.py to rebuild it."
        )
    if manifest.get("corpus_fingerprint") != source_fingerprint:
        raise JdtRelatedIndexStale(
            "The JDT training corpus has changed since the related-bug index was built. "
            "Run scripts/build_jdt_sbert_index.py to rebuild it."
        )

    try:
        if _file_sha256(embeddings_path) != manifest.get("embeddings_sha256"):
            raise JdtRelatedIndexUnavailable("The active JDT embedding file failed integrity validation.")
        if _file_sha256(metadata_path) != manifest.get("metadata_sha256"):
            raise JdtRelatedIndexUnavailable("The active JDT metadata file failed integrity validation.")
        embeddings = np.load(embeddings_path, allow_pickle=False)
        metadata = pd.read_parquet(metadata_path)
    except (OSError, ValueError, ImportError) as error:
        raise JdtRelatedIndexUnavailable(
            f"The active JDT related-bug index cannot be read ({type(error).__name__})."
        ) from error

    if not isinstance(manifest.get("row_count"), int) or len(metadata) != manifest["row_count"]:
        raise JdtRelatedIndexUnavailable("The active JDT related-bug index has inconsistent row counts.")
    if list(metadata.columns) != _METADATA_COLUMNS:
        raise JdtRelatedIndexUnavailable("The active JDT related-bug metadata has an invalid schema.")
    try:
        embeddings = _validate_embeddings(embeddings, len(metadata))
    except (TypeError, ValueError) as error:
        raise JdtRelatedIndexUnavailable(
            f"The active JDT related-bug embeddings are invalid: {error}"
        ) from error
    return JdtRelatedIndex(embeddings, metadata, manifest, generation)


def load_jdt_sbert_index(
    *,
    source_path: str | Path = SOURCE_PATH,
    cache_dir: str | Path = INDEX_ROOT,
) -> JdtRelatedIndex:
    """Load a published index, rejecting missing, stale, or incomplete caches."""
    source = Path(source_path).resolve()
    root = Path(cache_dir).resolve()
    fingerprint = _source_fingerprint(source)
    pointer_path = root / "CURRENT"
    try:
        generation = pointer_path.read_text(encoding="ascii").strip()
    except OSError as error:
        raise JdtRelatedIndexUnavailable(
            "The JDT related-bug index has not been built. Run "
            "scripts/build_jdt_sbert_index.py before using this endpoint."
        ) from error

    cache_key = (str(root), str(source))
    with _INDEX_LOCK:
        cached = _INDEX_CACHE.get(cache_key)
        if cached is not None and cached[0] == generation and cached[1] == fingerprint:
            return cached[2]
        index = _load_generation(
            generation,
            root=root,
            source_fingerprint=fingerprint,
        )
        _INDEX_CACHE[cache_key] = (generation, fingerprint, index)
        return index


def _utc_timestamp(value: datetime | str) -> pd.Timestamp:
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError("query_timestamp must be a valid timezone-aware timestamp.") from error
    if parsed.tzinfo is None:
        raise ValueError("query_timestamp must include a timezone.")
    return parsed.tz_convert("UTC")


def _bug_id_key(value: object) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value).strip()


def find_jdt_related_bugs(
    title: str,
    description: str = "",
    *,
    query_timestamp: datetime | str,
    component: str = "",
    top_k: int = 10,
    source_bug_id: str | int | None = None,
    index: JdtRelatedIndex | None = None,
    source_path: str | Path = SOURCE_PATH,
    cache_dir: str | Path = INDEX_ROOT,
    query_embedder: Callable[[str, str, str], object] | None = None,
) -> list[dict]:
    """Rank JDT history available before the query; this is not duplicate classification."""
    if not isinstance(title, str) or not isinstance(description, str):
        raise TypeError("title and description must be strings.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    cutoff = _utc_timestamp(query_timestamp)
    current_index = index or load_jdt_sbert_index(source_path=source_path, cache_dir=cache_dir)

    assignment_times = pd.to_datetime(
        current_index.metadata["assignment_time"], utc=True, errors="coerce"
    )
    eligible = (assignment_times < cutoff).fillna(False).to_numpy(copy=True)
    if source_bug_id is not None:
        source_key = _bug_id_key(source_bug_id)
        eligible &= current_index.metadata["bug_id"].map(_bug_id_key).ne(source_key).to_numpy()
    if not eligible.any():
        return []

    embed_query = query_embedder or embed_bug
    query_vector = np.asarray(
        embed_query(title, description, component or ""), dtype=np.float32
    )
    candidate_metadata = current_index.metadata.loc[eligible].reset_index(drop=True)
    scores = cosine_similarity_matrix(query_vector, current_index.embeddings[eligible])
    query_component = str(component or "").strip().casefold()
    component_match = (
        candidate_metadata["component"].astype(str).str.strip().str.casefold()
        .eq(query_component).to_numpy()
        if query_component
        else np.zeros(len(candidate_metadata), dtype=bool)
    )
    contextual_scores = np.minimum(
        1.0,
        scores + component_match.astype(np.float32) * COMPONENT_CONTEXT_BOOST,
    )
    order = sorted(
        range(len(scores)),
        key=lambda position: (
            -float(contextual_scores[position]),
            -float(scores[position]),
            _bug_id_key(candidate_metadata.iloc[position]["bug_id"]),
        ),
    )

    related_bugs = []
    for position in order[:top_k]:
        row = candidate_metadata.iloc[position]
        related_bugs.append({
            "bug_id": str(row["bug_id"]),
            "title": str(row["title"]),
            "description": str(row["description"]),
            "raw_cosine_similarity": float(scores[position]),
            "contextual_ranking_score": float(contextual_scores[position]),
        })
    return related_bugs
