"""TF-IDF retrieval over previously resolved Eclipse bug reports."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.scoring.config import DUPLICATE_COSINE_THRESHOLD, DUPLICATE_TOP_K

INDEX_PATH = Path("data/processed/tfidf.joblib")
RESOLVED = {"RESOLVED", "VERIFIED", "CLOSED"}
_index = None
_index_mtime = None
_exclude_id: ContextVar[int | None] = ContextVar("bugwise_query_bug_id", default=None)


@contextmanager
def exclude_query_bug(bug_id: int | None):
    token = _exclude_id.set(int(bug_id) if bug_id is not None else None)
    try:
        yield
    finally:
        _exclude_id.reset(token)


class SimilarityIndex:
    def fit(self, bugs: pd.DataFrame):
        self.bugs = bugs.copy().reset_index(drop=True)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                          sublinear_tf=True, min_df=2)
        documents = (self.bugs["title"].fillna("").astype(str) + " " +
                     self.bugs["description"].fillna("").astype(str)).tolist()
        self.matrix = self.vectorizer.fit_transform(documents)
        return self

    def save(self, path: str | Path = INDEX_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path = INDEX_PATH):
        return joblib.load(path)

    def find(self, title: str, description: str, product: str | None,
             component: str | None, top_k: int = 10,
             min_cosine_similarity: float = 0.0) -> list[dict]:
        if top_k <= 0:
            return []
        if not 0.0 <= float(min_cosine_similarity) <= 1.0:
            raise ValueError("min_cosine_similarity must be between 0 and 1")
        top_k = int(top_k)
        query = self.vectorizer.transform([f"{title or ''} {description or ''}"])
        scores = cosine_similarity(query, self.matrix).ravel()
        excluded = _exclude_id.get()
        if excluded is not None:
            scores[self.bugs["bug_id"].astype(int).eq(excluded).to_numpy()] = 0.0
        resolved_mask = self.bugs["status"].astype(str).str.upper().isin(RESOLVED).to_numpy()
        scores[~resolved_mask] = 0.0
        candidates = []
        for index in np.argsort(scores)[::-1]:
            if scores[index] <= min_cosine_similarity:
                break
            row = self.bugs.iloc[index]
            same_product = bool(product) and str(row["product"]).casefold() == str(product).casefold()
            same_component = bool(component) and str(row["component"]).casefold() == str(component).casefold()
            adjusted = float(scores[index]) * (1.1 if same_product else 1.0) * (1.1 if same_component else 1.0)
            candidates.append({
                "bug_id": int(row["bug_id"]), "similarity": min(1.0, adjusted),
                "cosine_similarity": float(scores[index]),
                "assignee": row.get("assignee"), "resolution": row.get("resolution"),
                "resolved_at": row.get("resolved_at"), "component": row.get("component"),
                "product": row.get("product"), "title": row.get("title"),
            })
        candidates.sort(key=lambda item: (-item["similarity"], item["bug_id"]))
        unique, found = set(), []
        for item in candidates:
            if item["bug_id"] in unique:
                continue
            unique.add(item["bug_id"])
            found.append(item)
            if len(found) >= max(0, top_k):
                break
        return found


def build_index(bugs: pd.DataFrame, path: str | Path = INDEX_PATH) -> SimilarityIndex:
    global _index, _index_mtime
    _index = SimilarityIndex().fit(bugs)
    _index.save(path)
    _index_mtime = Path(path).stat().st_mtime
    return _index


def _load_index() -> SimilarityIndex:
    global _index, _index_mtime
    if not INDEX_PATH.exists():
        source = Path("data/processed/bugs.parquet")
        if not source.exists():
            raise FileNotFoundError("Build the processed bug data and TF-IDF index first.")
        build_index(pd.read_parquet(source), INDEX_PATH)
    modified = INDEX_PATH.stat().st_mtime
    if _index is None or modified != _index_mtime:
        _index = SimilarityIndex.load(INDEX_PATH)
        _index_mtime = modified
    return _index


def find_similar(title: str, description: str, product: str | None,
                 component: str | None, top_k: int = DUPLICATE_TOP_K,
                 min_cosine_similarity: float = DUPLICATE_COSINE_THRESHOLD) -> list[dict]:
    """Return ranked resolved issues with similarity metadata and assignee evidence."""
    return _load_index().find(title, description, product, component,
                              min(int(top_k), DUPLICATE_TOP_K),
                              min_cosine_similarity)
