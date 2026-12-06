"""SBERT-based semantic similarity for bug reports.

Uses sentence-transformers/all-MiniLM-L6-v2 to produce 384-dimensional
L2-normalised embeddings.  The model is loaded once as a module-level
singleton so it is never re-loaded on subsequent API calls.

Embeddings for the full historical resolved-bug corpus are precomputed and
cached to disk (data/processed/sbert_embeddings.npy +
data/processed/sbert_metadata.parquet).  On every new query the cache is
reused; re-generation is only triggered when the underlying parquet source
file is newer than the cached arrays.

Design constraints
------------------
* CPU-only – no GPU code paths are used.
* No future-data leakage – the caller is responsible for filtering the
  corpus to resolved bugs whose resolved_at timestamp is BEFORE the target
  bug's created_at.  ``find_similar_sbert`` accepts an optional
  ``cutoff_dt`` argument for this purpose.
* Thread-safety – embedding generation and caching use module-level locks
  so concurrent API workers share one copy of the model and one copy of
  the matrix.
* Backward compatibility – this module is completely independent of the
  existing TF-IDF ``SimilarityIndex`` (``src/bugsim/similarity.py``) which
  remains unchanged.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_BASE = Path("data/processed")
EMBEDDINGS_PATH = _BASE / "sbert_embeddings.npy"
METADATA_PATH   = _BASE / "sbert_metadata.parquet"
SOURCE_PATH     = _BASE / "bugs.parquet"

# ---------------------------------------------------------------------------
# SBERT model name
# ---------------------------------------------------------------------------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
RESOLVED_STATUSES = {"RESOLVED", "VERIFIED", "CLOSED"}

# ---------------------------------------------------------------------------
# Module-level singletons (lazy-initialised)
# ---------------------------------------------------------------------------
_model      = None
_model_lock = threading.Lock()

_index_embeddings: Optional[np.ndarray] = None   # shape (N, 384), float32
_index_metadata:   Optional[pd.DataFrame] = None  # columns: bug_id, assignee, component, ...
_index_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def get_model():
    """Return the global SentenceTransformer singleton (CPU device).

    The model is loaded the first time this function is called.  Subsequent
    calls are essentially free (mutex check only).

    Raises
    ------
    ImportError
        If sentence-transformers is not installed in the active environment.
    RuntimeError
        If the model cannot be loaded from the Hub or local cache.
    """
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:          # double-checked locking
            return _model
        try:
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed.  "
                "Run: pip install sentence-transformers"
            ) from exc
        logger.info("Loading SBERT model '%s' (CPU) …", MODEL_NAME)
        model_source = MODEL_NAME
        try:
            # Resolve a cached snapshot without a Hub metadata/network request.
            # If no local snapshot exists, keep the model ID so the standard
            # SentenceTransformer download behavior remains available.
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            model_source = snapshot_download(MODEL_NAME, local_files_only=True)
        except Exception:
            logger.debug("No complete local SBERT snapshot found; using model ID.", exc_info=True)
        _model = SentenceTransformer(model_source, device="cpu")
        logger.info("SBERT model loaded.  Embedding dimension: %d", EMBEDDING_DIM)
    return _model


def embed_texts(texts: Sequence[str | None], batch_size: int = 64,
                show_progress: bool = False) -> np.ndarray:
    """Encode a list of strings into L2-normalised 384-d float32 vectors.

    Parameters
    ----------
    texts:
        Input strings.  Empty or whitespace-only strings are replaced with a
        single space so the model still returns a valid vector.
    batch_size:
        How many texts to encode in one forward pass.
    show_progress:
        Whether to display a tqdm progress bar (useful for large corpora).

    Returns
    -------
    np.ndarray of shape ``(len(texts), 384)``, dtype ``float32``, L2-normalised.
    """
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise TypeError("texts must be a sequence of strings or None values")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    if any(value is not None and not isinstance(value, str) for value in texts):
        raise TypeError("each text must be a string or None")
    cleaned = [(t or "").strip() or " " for t in texts]
    model = get_model()
    vectors = model.encode(
        cleaned,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,       # L2-normalise so cosine = dot-product
        convert_to_numpy=True,
        device="cpu",
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape != (len(cleaned), EMBEDDING_DIM):
        raise ValueError(
            f"Model returned embeddings with shape {vectors.shape}; expected "
            f"({len(cleaned)}, {EMBEDDING_DIM})."
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Model returned non-finite embedding values")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, norms, out=vectors, where=norms > 0)
    return vectors


def embed_bug(title: str, description: str, component: str = "") -> np.ndarray:
    """Embed a single bug report from its title + description + component.

    Returns
    -------
    np.ndarray of shape ``(384,)``, dtype ``float32``, L2-normalised.
    """
    text = _bug_text(title, description, component)
    result = embed_texts([text])
    return result[0]


def cosine_similarity_matrix(query: np.ndarray,
                              corpus: np.ndarray) -> np.ndarray:
    """Return cosine similarities between ``query`` and every row in ``corpus``.

    Both arrays must already be L2-normalised (which ``embed_texts`` guarantees).
    Under L2 normalisation cosine similarity equals dot product, so this is a
    simple matrix multiply.

    Parameters
    ----------
    query:
        Shape ``(D,)`` or ``(1, D)``.
    corpus:
        Shape ``(N, D)``.

    Returns
    -------
    np.ndarray of shape ``(N,)`` with values in ``[-1, 1]`` (practically in
    ``[0, 1]`` for natural-language embeddings).
    """
    try:
        q = np.asarray(query, dtype=np.float32).ravel()
        c = np.asarray(corpus, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("Query and corpus must contain numeric embedding values") from exc
    if q.shape[0] != EMBEDDING_DIM:
        raise ValueError(
            f"Query embedding has {q.shape[0]} dimensions; expected {EMBEDDING_DIM}."
        )
    if c.ndim != 2 or c.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Corpus must be (N, {EMBEDDING_DIM}); got shape {c.shape}."
        )
    if not np.isfinite(q).all() or not np.isfinite(c).all():
        raise ValueError("Embeddings must contain only finite values")
    q_norm = float(np.linalg.norm(q))
    c_norms = np.linalg.norm(c, axis=1, keepdims=True)
    if q_norm == 0 or np.any(c_norms == 0):
        raise ValueError("Cosine similarity is undefined for zero-length embeddings")
    q = q / q_norm
    c = c / c_norms
    scores = c @ q
    return scores


# ---------------------------------------------------------------------------
# Embedding cache (precomputed historical corpus)
# ---------------------------------------------------------------------------

def _bug_text(title: str, description: str, component: str = "") -> str:
    parts = [str(title or "").strip(), str(description or "").strip()]
    component_text = str(component or "").strip()
    if component_text:
        parts.append(f"Component: {component_text}")
    return " ".join(p for p in parts if p) or " "


def build_sbert_index(bugs: pd.DataFrame,
                      embeddings_path: Path = EMBEDDINGS_PATH,
                      metadata_path: Path   = METADATA_PATH,
                      batch_size: int = 64,
                      show_progress: bool   = False) -> tuple[np.ndarray, pd.DataFrame]:
    """Generate and persist SBERT embeddings for resolved bugs in ``bugs``.

    Only bugs whose ``status`` is in RESOLVED_STATUSES and whose ``assignee``
    is non-null are included.

    Parameters
    ----------
    bugs:
        DataFrame with at least: bug_id, title, description, component,
        product, status, assignee, resolved_at, created_at.
    embeddings_path / metadata_path:
        Where to persist the cache.
    batch_size:
        Batch size for embedding generation.
    show_progress:
        Display tqdm bar.

    Returns
    -------
    embeddings: np.ndarray  shape (N, 384)
    metadata:   pd.DataFrame
    """
    if not isinstance(bugs, pd.DataFrame):
        raise TypeError("bugs must be a pandas DataFrame")
    required_columns = {"status", "assignee"}
    missing_columns = required_columns - set(bugs.columns)
    if missing_columns:
        raise ValueError(f"bugs is missing required columns: {sorted(missing_columns)}")

    resolved = bugs[
        bugs["status"].astype(str).str.upper().isin(RESOLVED_STATUSES)
        & bugs["assignee"].notna()
    ].copy().reset_index(drop=True)

    if resolved.empty:
        raise ValueError("No resolved+assigned bugs found; cannot build SBERT index.")

    logger.info("Building SBERT index for %d resolved bugs …", len(resolved))
    texts = [
        _bug_text(
            str(row.get("title") or ""),
            str(row.get("description") or ""),
            str(row.get("component") or ""),
        )
        for _, row in resolved.iterrows()
    ]
    embeddings = embed_texts(texts, batch_size=batch_size, show_progress=show_progress)

    # Persist
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(embeddings_path), embeddings)

    meta_cols = [c for c in
                 ["bug_id", "title", "assignee", "component", "product",
                  "status", "resolution", "resolved_at", "created_at"]
                 if c in resolved.columns]
    metadata = resolved[meta_cols].copy()
    metadata.to_parquet(str(metadata_path), index=False)

    logger.info(
        "SBERT index saved: %d vectors at '%s'", len(embeddings), embeddings_path
    )
    return embeddings, metadata


def _load_or_build_index() -> tuple[np.ndarray, pd.DataFrame]:
    """Load cached embeddings, rebuilding from source if cache is stale."""
    global _index_embeddings, _index_metadata

    with _index_lock:
        # Already loaded in memory?
        if _index_embeddings is not None and _index_metadata is not None:
            return _index_embeddings, _index_metadata

        # Cache files exist and are fresh?
        if (EMBEDDINGS_PATH.exists() and METADATA_PATH.exists()
                and SOURCE_PATH.exists()):
            source_mtime = SOURCE_PATH.stat().st_mtime
            cache_mtime  = min(EMBEDDINGS_PATH.stat().st_mtime,
                               METADATA_PATH.stat().st_mtime)
            if cache_mtime >= source_mtime:
                logger.info("Loading cached SBERT embeddings from '%s' …",
                            EMBEDDINGS_PATH)
                _index_embeddings = np.load(str(EMBEDDINGS_PATH))
                _index_metadata   = pd.read_parquet(str(METADATA_PATH))
                return _index_embeddings, _index_metadata

        # Build from source
        if not SOURCE_PATH.exists():
            raise FileNotFoundError(
                f"Source bug data not found at '{SOURCE_PATH}'.  "
                "Run the data pipeline first (scripts/run_pipeline_demo.py)."
            )
        bugs = pd.read_parquet(str(SOURCE_PATH))
        _index_embeddings, _index_metadata = build_sbert_index(bugs)
        return _index_embeddings, _index_metadata


# ---------------------------------------------------------------------------
# Main public API – find similar resolved bugs using SBERT
# ---------------------------------------------------------------------------

def find_similar_sbert(
    title: str,
    description: str,
    component: str = "",
    product: str   = "",
    top_k: int     = 10,
    exclude_bug_id: Optional[int] = None,
    cutoff_dt: Optional[str] = None,
) -> list[dict]:
    """Find the top-k historically resolved bugs most semantically similar to
    the query bug, using SBERT cosine similarity.

    Parameters
    ----------
    title / description / component / product:
        Fields of the incoming bug.
    top_k:
        Maximum number of results to return.
    exclude_bug_id:
        If set, this bug_id is excluded from results (prevents a bug from
        matching itself).
    cutoff_dt:
        ISO-8601 timestamp string.  When provided, only bugs whose
        ``resolved_at`` (or ``created_at`` as fallback) is STRICTLY BEFORE
        this timestamp are considered candidates.  This prevents future-data
        leakage during evaluation.

    Returns
    -------
    List of dicts, each containing::

        {
          "bug_id":    int,
          "title":     str,
          "similarity": float,   # cosine similarity in [0, 1]
          "assignee":  str | None,
          "component": str | None,
          "product":   str | None,
          "resolution": str | None,
          "resolved_at": str | None,
        }

    Sorted descending by similarity score.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer")
    if top_k <= 0:
        return []

    title = str(title or "")
    description = str(description or "")
    component = str(component or "")
    product = str(product or "")

    embeddings, metadata = _load_or_build_index()

    # --- temporal filter (no future leakage) --------------------------------
    valid_mask = np.ones(len(metadata), dtype=bool)

    if exclude_bug_id is not None:
        bid_col = metadata["bug_id"].astype(int) if "bug_id" in metadata.columns else pd.Series([], dtype=int)
        valid_mask &= (bid_col != int(exclude_bug_id)).to_numpy()

    if cutoff_dt is not None:
        cutoff_ts = pd.to_datetime(cutoff_dt, utc=True, errors="coerce")
        if pd.isna(cutoff_ts):
            raise ValueError(f"Invalid cutoff_dt timestamp: {cutoff_dt!r}")
        if "resolved_at" in metadata.columns:
            dates = metadata["resolved_at"]
            if "created_at" in metadata.columns:
                dates = dates.fillna(metadata["created_at"])
        elif "created_at" in metadata.columns:
            dates = metadata["created_at"]
        else:
            # Without event timestamps the safe choice is to exclude all rows.
            valid_mask &= False
            dates = None
        if dates is not None:
            ts_series = pd.to_datetime(dates, utc=True, errors="coerce")
            valid_mask &= (ts_series < cutoff_ts).fillna(False).to_numpy()

    if not valid_mask.any():
        return []

    candidate_embeddings = embeddings[valid_mask]
    candidate_meta       = metadata[valid_mask].reset_index(drop=True)

    # --- embed query --------------------------------------------------------
    query_vec = embed_bug(title, description, component)

    # --- cosine similarity --------------------------------------------------
    scores = cosine_similarity_matrix(query_vec, candidate_embeddings)

    # --- component / product boost (same logic as TF-IDF index) ------------
    adjusted = scores.copy()
    if component and "component" in candidate_meta.columns:
        comp_lower = component.casefold()
        same_comp  = candidate_meta["component"].astype(str).str.casefold().eq(comp_lower).to_numpy()
        adjusted  += same_comp * 0.05        # small boost, keeps max at ~1.05 → clip below

    if product:
        prod_lower = product.casefold()
        same_prod  = candidate_meta["product"].astype(str).str.casefold().eq(prod_lower).to_numpy() \
                     if "product" in candidate_meta.columns else np.zeros(len(adjusted), dtype=bool)
        adjusted  += same_prod * 0.03

    adjusted = np.clip(adjusted, 0.0, 1.0)

    # --- top-k ---------------------------------------------------------------
    top_indices = np.argsort(adjusted)[::-1][:top_k]

    results = []
    for idx in top_indices:
        sim = float(adjusted[idx])
        if sim <= 0.0:
            break
        row = candidate_meta.iloc[idx]
        results.append({
            "bug_id":     int(row.get("bug_id", -1)),
            "title":      str(row.get("title") or ""),
            "similarity": round(sim, 6),
            "assignee":   row.get("assignee"),
            "component":  row.get("component"),
            "product":    row.get("product") if "product" in row.index else None,
            "resolution": row.get("resolution"),
            "resolved_at": str(row.get("resolved_at") or ""),
        })

    return results


def clear_index_cache() -> None:
    """Force the next call to reload embeddings from disk (or rebuild)."""
    global _index_embeddings, _index_metadata
    with _index_lock:
        _index_embeddings = None
        _index_metadata   = None
