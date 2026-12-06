"""Candidate developer scoring from the trained numeric pairwise model."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.bugsim.sbert_similarity import cosine_similarity_matrix, embed_bug
from src.ml.features import FEATURE_NAMES, create_pair_features
from src.scoring.config import SEMANTIC_MIN_HISTORY

MODEL_PATH = Path("data/processed/ml_model.joblib")
_bundle = None
_bundle_mtime = None


def _semantic_profiles_safe_for_bug(profiles: dict, bug: dict) -> bool:
    """Return whether all events in the semantic profiles precede this query."""
    target_time = pd.to_datetime(bug.get("created_at"), utc=True, errors="coerce")
    if pd.isna(target_time):
        target_time = pd.Timestamp.now(tz="UTC")
    profile_as_of = profiles.get("semantic_profile_as_of")
    if profile_as_of:
        cutoff = pd.to_datetime(profile_as_of, utc=True, errors="coerce")
        return bool(not pd.isna(cutoff) and target_time >= cutoff)
    latest_event = profiles.get("semantic_history_max_event_at")
    if not latest_event:
        return False
    latest = pd.to_datetime(latest_event, utc=True, errors="coerce")
    return bool(not pd.isna(latest) and target_time > latest)


def load_bundle(path: str | Path = MODEL_PATH) -> dict:
    return joblib.load(path)


def set_bundle(bundle: dict | None) -> None:
    global _bundle, _bundle_mtime
    _bundle, _bundle_mtime = bundle, None


def _get_bundle():
    global _bundle, _bundle_mtime
    if _bundle is not None and _bundle_mtime is None:
        return _bundle
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No trained BugWise model; run scripts/run_pipeline_demo.py first")
    mtime = MODEL_PATH.stat().st_mtime
    if _bundle is None or mtime != _bundle_mtime:
        _bundle = load_bundle(MODEL_PATH)
        _bundle_mtime = mtime
    return _bundle


def recommend(bug: dict, similar_bugs: list[dict], top_k: int = 20,
              candidates: list[str] | None = None) -> list[dict]:
    bundle = _get_bundle()
    known_developers = bundle["profiles"]["developer_ids"]
    if candidates is not None:
        developers = list(dict.fromkeys(str(c) for c in candidates))
    else:
        developers = list(known_developers)
    if not developers:
        return []
    features = [create_pair_features(bug, developer_id, bundle["profiles"], similar_bugs)
                for developer_id in developers]
    X = np.asarray([[row[name] for name in FEATURE_NAMES] for row in features], dtype=float)
    selected = X[:, bundle["feature_mask"]]
    scores = bundle["model"].predict_proba(selected)[:, list(bundle["model"].classes_).index(1)]
    semantic_profiles = bundle["profiles"].get("semantic_profiles")
    semantic_counts = bundle["profiles"].get("semantic_profile_counts", {})
    semantic_enabled = (
        isinstance(semantic_profiles, dict) and bool(semantic_profiles)
        and _semantic_profiles_safe_for_bug(bundle["profiles"], bug)
    )
    semantic_scores = {}
    if semantic_enabled:
        available_ids = [developer for developer in developers
                         if developer in semantic_profiles
                         and int(semantic_counts.get(developer, SEMANTIC_MIN_HISTORY)) >= SEMANTIC_MIN_HISTORY]
        if available_ids:
            query_embedding = embed_bug(
                str(bug.get("title") or ""),
                str(bug.get("description") or ""),
                str(bug.get("component") or ""),
            )
            centroids = np.vstack([semantic_profiles[developer] for developer in available_ids])
            similarities = cosine_similarity_matrix(query_embedding, centroids)
            semantic_scores = {
                developer: float(np.clip(similarity, 0.0, 1.0))
                for developer, similarity in zip(available_ids, similarities)
            }
    output = []
    product = str(bug.get("product") or "unknown").casefold()
    component = str(bug.get("component") or "unknown").casefold()
    key = f"{product}\u241f{component}"
    for developer_id, score, row in zip(developers, scores, features):
        profile = bundle["profiles"]["profiles"].get(developer_id, {
            "total_resolved": 0, "temporal_total_resolved": 0.0,
            "distinct_components": 0, "component_stats": {}, "product_stats": {}
        })
        evidence = {key_name: float(value) for key_name, value in row.items()}
        total_res = float(profile.get("total_resolved", 0))
        evidence["total_resolved"] = total_res
        evidence["temporal_total_resolved"] = float(profile.get("temporal_total_resolved", total_res))
        cstat = profile.get("component_stats", {}).get(key, {})
        c_res = float(cstat.get("resolved_count", row.get("component_resolved_count", 0)))
        evidence["temporal_component_resolved_count"] = float(cstat.get("temporal_resolved_count", c_res))
        if semantic_enabled:
            pstat = profile.get("product_stats", {}).get(product, {})
            evidence["temporal_product_resolved_count"] = float(
                pstat.get("temporal_resolved_count", pstat.get("resolved_count", 0))
            )
        evidence["distinct_components"] = float(profile.get("distinct_components", 0))
        if semantic_enabled:
            evidence["semantic_similarity"] = float(semantic_scores.get(developer_id, 0.0))
            evidence["semantic_profile_count"] = float(semantic_counts.get(developer_id, 0))
            evidence["semantic_profile_available"] = float(developer_id in semantic_scores)
        output.append({"developer_id": developer_id, "relevance_score": float(score),
                       "feature_evidence": evidence})
    output.sort(key=lambda item: (-item["relevance_score"], item["developer_id"]))
    return output[:max(0, int(top_k))]
