"""Developer profiles and component/product expertise statistics."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix

from src.app.db import connect
from src.bugsim.sbert_similarity import _bug_text, embed_texts
from src.scoring.config import SEMANTIC_MIN_HISTORY
from src.scoring.config import RECENCY_HALF_LIFE_DAYS

RESOLVED = {"RESOLVED", "VERIFIED", "CLOSED"}


def resolved_history_as_of(bugs: pd.DataFrame, as_of) -> pd.DataFrame:
    """Return assigned resolved bugs whose resolution was known before ``as_of``."""
    if not isinstance(bugs, pd.DataFrame):
        raise TypeError("bugs must be a pandas DataFrame")
    required = {"status", "assignee", "resolved_at", "created_at"}
    missing = required - set(bugs.columns)
    if missing:
        raise ValueError(f"bugs is missing required columns: {sorted(missing)}")
    cutoff = pd.to_datetime(as_of, utc=True, errors="coerce")
    if pd.isna(cutoff):
        raise ValueError(f"Invalid as_of timestamp: {as_of!r}")
    resolved = bugs[bugs["status"].astype(str).str.upper().isin(RESOLVED)
                    & bugs["assignee"].notna()].copy()
    event_time = pd.to_datetime(
        resolved["resolved_at"].fillna(resolved["created_at"]),
        utc=True, errors="coerce",
    )
    return resolved.loc[(event_time < cutoff).fillna(False)].copy()


def build_profiles(bugs: pd.DataFrame, db_path=None, as_of=None,
                   include_semantic: bool = False,
                   semantic_min_history: int = SEMANTIC_MIN_HISTORY) -> dict:
    if (isinstance(semantic_min_history, bool)
            or not isinstance(semantic_min_history, int)
            or semantic_min_history < 1):
        raise ValueError("semantic_min_history must be a positive integer")
    profile_as_of = None
    if as_of is None:
        resolved = bugs[bugs["status"].astype(str).str.upper().isin(RESOLVED)
                        & bugs["assignee"].notna()].copy()
        ref_time = None
    else:
        cutoff = pd.to_datetime(as_of, utc=True, errors="coerce")
        if pd.isna(cutoff):
            raise ValueError(f"Invalid as_of timestamp: {as_of!r}")
        profile_as_of = cutoff.isoformat()
        resolved = resolved_history_as_of(bugs, cutoff)
        ref_time = cutoff
    resolved["assignee"] = resolved["assignee"].astype(str)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 sublinear_tf=True, min_df=2)
    docs = (resolved["title"].fillna("") + " " + resolved["description"].fillna("")).tolist()
    if not docs:
        raise ValueError("No resolved, assigned bugs are available to build developer profiles")
    matrix = vectorizer.fit_transform(docs)
    stats = {}
    centroids = {}
    if ref_time is None:
        resolved_times = pd.to_datetime(resolved["resolved_at"].fillna(resolved["created_at"]), utc=True).dropna()
        ref_time = resolved_times.max() if len(resolved_times) else None
    for developer, indexes in resolved.groupby("assignee").groups.items():
        positions = np.fromiter((resolved.index.get_loc(i) for i in indexes), dtype=int)
        rows = matrix[positions]
        centroids[str(developer)] = csr_matrix(np.asarray(rows.mean(axis=0), dtype=float))
        history = resolved.loc[list(indexes)]
        by_component = {}
        by_product = {}
        for (product, component), group in history.groupby(["product", "component"], dropna=False):
            by_component[f"{product}\u241f{component}"] = {
                "resolved_count": int(group["bug_id"].count()),
                "temporal_resolved_count": _calculate_temporal_count(group, ref_time),
                "last_activity_at": _latest(group),
            }
        for product, group in history.groupby("product", dropna=False):
            by_product[str(product)] = {
                "resolved_count": int(group["bug_id"].count()),
                "temporal_resolved_count": _calculate_temporal_count(group, ref_time),
                "last_activity_at": _latest(group),
            }
        temporal_sum = sum(c.get("temporal_resolved_count", float(c["resolved_count"])) for c in by_component.values())
        stats[str(developer)] = {
            "total_resolved": int(len(history)),
            "temporal_total_resolved": float(round(temporal_sum, 4)),
            "distinct_components": int(history["component"].nunique()),
            "component_stats": by_component, "product_stats": by_product,
        }
    bundle = {"vectorizer": vectorizer, "centroids": centroids, "profiles": stats,
              "developer_ids": sorted(stats),
              "severity_map": {value: index + 1 for index, value in enumerate(
                  sorted(resolved["severity"].fillna("unknown").astype(str).str.casefold().unique()))},
              "priority_map": {value: index + 1 for index, value in enumerate(
                  sorted(resolved["priority"].fillna("unknown").astype(str).str.casefold().unique()))}}
    if include_semantic:
        semantic_texts = [
            _bug_text(
                "" if pd.isna(row.get("title")) else str(row.get("title")),
                "" if pd.isna(row.get("description")) else str(row.get("description")),
                "" if pd.isna(row.get("component")) else str(row.get("component")),
            )
            for _, row in resolved.iterrows()
        ]
        semantic_embeddings = embed_texts(semantic_texts)
        semantic_profiles = {}
        semantic_counts = {}
        minimum = int(semantic_min_history)
        for developer, indexes in resolved.groupby("assignee").groups.items():
            positions = np.fromiter(
                (resolved.index.get_loc(index) for index in indexes), dtype=int
            )
            count = len(positions)
            semantic_counts[str(developer)] = count
            if count < minimum:
                continue
            centroid = semantic_embeddings[positions].mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0:
                semantic_profiles[str(developer)] = (centroid / norm).astype(np.float32)
        bundle["semantic_profiles"] = semantic_profiles
        bundle["semantic_profile_counts"] = semantic_counts
        event_times = pd.to_datetime(
            resolved["resolved_at"].fillna(resolved["created_at"]),
            utc=True, errors="coerce",
        ).dropna()
        latest_event = event_times.max() if len(event_times) else None
        bundle["semantic_profile_as_of"] = profile_as_of
        bundle["semantic_history_max_event_at"] = (
            latest_event.isoformat() if latest_event is not None else None
        )
    if db_path is not False:
        _write_stats(bugs, stats, db_path)
    return bundle


def _latest(group: pd.DataFrame) -> str | None:
    values = group["resolved_at"].fillna(group["created_at"]).dropna()
    return str(values.max()) if len(values) else None


def _calculate_temporal_count(group: pd.DataFrame, ref_time: pd.Timestamp | None = None,
                              decay_days: float = RECENCY_HALF_LIFE_DAYS) -> float:
    timestamps = pd.to_datetime(group["resolved_at"].fillna(group["created_at"]), utc=True).dropna().tolist()
    if not timestamps:
        return float(len(group))
    if ref_time is None:
        ref_time = max(timestamps)
    total = sum(np.power(0.5, max(0.0, (ref_time - ts).total_seconds() / 86400.0)
                            / max(float(decay_days), 1e-9))
                for ts in timestamps)
    return float(round(total, 4))


def _write_stats(bugs: pd.DataFrame, stats: dict, db_path=None) -> None:
    with connect(db_path) as db:
        for developer, profile in stats.items():
            email = developer if "@" in developer else None
            name = developer.split("@")[0].replace(".", " ").replace("_", " ").title()
            db.execute("INSERT INTO developers(developer_id,name,email) VALUES(?,?,?) "
                       "ON CONFLICT(developer_id) DO UPDATE SET name=excluded.name,email=excluded.email",
                       (developer, name, email))
            for key, value in profile["component_stats"].items():
                product, component = key.split("\u241f", 1)
                db.execute("INSERT INTO developer_component_stats VALUES(?,?,?,?,?) "
                           "ON CONFLICT(developer_id,product,component) DO UPDATE SET "
                           "resolved_count=excluded.resolved_count,last_activity_at=excluded.last_activity_at",
                           (developer, product, component, value["resolved_count"], value["last_activity_at"]))
        for developer in stats:
            open_count = int(((bugs["assignee"].astype(str) == developer)
                              & ~bugs["status"].astype(str).str.upper().isin(RESOLVED)).sum())
            db.execute("INSERT INTO workload(developer_id,open_bug_count) VALUES(?,?) "
                       "ON CONFLICT(developer_id) DO UPDATE SET open_bug_count=excluded.open_bug_count",
                       (developer, open_count))


def save_profiles(bundle: dict, path="data/processed/dev_profiles.joblib") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_profiles(path="data/processed/dev_profiles.joblib") -> dict:
    return joblib.load(path)
