"""Numeric pairwise features for a (bug report, candidate developer) pair."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from sklearn.metrics.pairwise import cosine_similarity

FEATURE_NAMES = ["tfidf_sim", "component_resolved_count", "product_resolved_count",
                 "component_match", "product_match", "similar_bug_hits",
                 "similar_bug_max_sim", "severity_encoded", "priority_encoded",
                 "days_since_last"]
SENTINEL_DAYS = 9999.0


def create_pair_features(bug: dict, developer_id: str, profiles: dict,
                         similar_bugs: list[dict] | None = None,
                         now: datetime | None = None) -> dict[str, float]:
    similar_bugs = similar_bugs or []
    vectorizer = profiles["vectorizer"]
    query = vectorizer.transform([f"{bug.get('title', '') or ''} {bug.get('description', '') or ''}"])
    centroid = profiles["centroids"].get(str(developer_id))
    tfidf_sim = float(cosine_similarity(query, centroid)[0, 0]) if centroid is not None else 0.0
    return _compose_features(bug, str(developer_id), profiles, similar_bugs, tfidf_sim, now)


def create_pair_features_batch(bug: dict, developer_ids: list[str], profiles: dict,
                               similar_bugs: list[dict] | None = None,
                               now: datetime | None = None) -> list[dict[str, float]]:
    """Compute one text vector and all candidate centroid similarities in one sparse call."""
    similar_bugs = similar_bugs or []
    vectorizer = profiles["vectorizer"]
    query = vectorizer.transform([f"{bug.get('title', '') or ''} {bug.get('description', '') or ''}"])
    empty = csr_matrix((1, query.shape[1]), dtype=float)
    centroids = [profiles["centroids"].get(str(dev), empty) for dev in developer_ids]
    centroid_matrix = vstack(centroids, format="csr") if centroids else empty
    similarities = cosine_similarity(query, centroid_matrix).ravel() if centroids else np.asarray([])
    return [_compose_features(bug, str(dev), profiles, similar_bugs, float(sim), now)
            for dev, sim in zip(developer_ids, similarities)]


def _compose_features(bug: dict, developer_id: str, profiles: dict,
                      similar_bugs: list[dict], tfidf_sim: float,
                      now: datetime | None) -> dict[str, float]:
    profile = profiles["profiles"].get(str(developer_id), {})
    product = str(bug.get("product") or "unknown").casefold()
    component = str(bug.get("component") or "unknown").casefold()
    cstat = profile.get("component_stats", {}).get(f"{product}\u241f{component}", {})
    pstat = profile.get("product_stats", {}).get(product, {})
    assigned_similar = [item for item in similar_bugs
                        if str(item.get("assignee") or "") == str(developer_id)]
    last = cstat.get("last_activity_at") or pstat.get("last_activity_at")
    days = _days_between(last, now) if last else SENTINEL_DAYS
    return {
        "tfidf_sim": max(0.0, tfidf_sim),
        "component_resolved_count": float(cstat.get("resolved_count", 0)),
        "product_resolved_count": float(pstat.get("resolved_count", 0)),
        "component_match": float(bool(cstat.get("resolved_count", 0))),
        "product_match": float(bool(pstat.get("resolved_count", 0))),
        "similar_bug_hits": float(len(assigned_similar)),
        "similar_bug_max_sim": float(max((float(item.get("similarity", 0)) for item in assigned_similar), default=0)),
        "severity_encoded": float(_encode(bug.get("severity"), profiles.get("severity_map", {}))),
        "priority_encoded": float(_encode(bug.get("priority"), profiles.get("priority_map", {}))),
        "days_since_last": float(days),
    }


def _encode(value, mapping) -> int:
    return int(mapping.get(str(value or "unknown").casefold(), 0))


def _days_between(value: str | None, now: datetime | None) -> float:
    if not value:
        return SENTINEL_DAYS
    try:
        last = pd.Timestamp(value).to_pydatetime()
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        return float(max(0, (current - last).total_seconds() / 86400))
    except (ValueError, TypeError, OverflowError):
        return SENTINEL_DAYS


def features_to_array(features: dict[str, float]) -> np.ndarray:
    return np.asarray([[float(features.get(name, 0.0)) for name in FEATURE_NAMES]], dtype=float)
