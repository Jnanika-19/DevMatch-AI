"""Uncalibrated evidence confidence, or a calibrator when held-out data exists."""

import math

from src.scoring.config import CONFIDENCE_LOW, CONFIDENCE_RECOMMENDED

EVIDENCE_KEYS = ("tfidf_sim", "component_resolved_count", "product_resolved_count",
                 "similar_bug_hits", "similar_bug_max_sim", "semantic_similarity")
JDT_EVIDENCE_SUPPORT_TYPE = "heuristic evidence support; uncalibrated"


def confidence(relevance_score: float, feature_evidence: dict,
               calibrator=None) -> tuple[float, bool, str]:
    if calibrator is not None:
        value = float(calibrator.predict_proba([[float(relevance_score)]])[0][1])
    else:
        evidence_count = sum(float(feature_evidence.get(key, 0) or 0) > 0
                             for key in EVIDENCE_KEYS)
        value = min(1.0, evidence_count / 5.0) * float(relevance_score)
    insufficient = not any(float(feature_evidence.get(key, 0) or 0) > 0 for key in EVIDENCE_KEYS)
    if value >= CONFIDENCE_RECOMMENDED and not insufficient:
        status = "recommended"
    elif value >= CONFIDENCE_LOW and not insufficient:
        status = "low_confidence"
    else:
        status = "manual_review"
    return max(0.0, min(1.0, value)), insufficient, status


def jdt_evidence_support(member2_evidence: dict) -> float:
    """Return Member 3's JDT evidence-support heuristic (not a probability).

    Formula: 0.25 * (I(history_count > 0) + I(component_count > 0)
    + I(days_since_last_component is not None) + I(similar_bug_count > 0)).

    A missing or explicit ``None`` value contributes zero to its indicator.
    Present count values must be finite nonnegative integers; present recency
    values must be finite nonnegative numbers. Invalid present values raise
    ``ValueError`` rather than being silently treated as absent. The LinearSVC
    margin is intentionally not accepted or read by this function.
    """
    if not isinstance(member2_evidence, dict):
        raise ValueError("Member 2 evidence must be a dictionary.")

    history = _jdt_count_indicator(member2_evidence, "historical_verified_bug_count")
    component = _jdt_count_indicator(member2_evidence, "verified_component_assignment_count")
    similar = _jdt_count_indicator(member2_evidence, "similar_bug_count")
    days = member2_evidence.get("days_since_last_component")
    recency_available = False
    if days is not None:
        if isinstance(days, bool):
            raise ValueError("days_since_last_component must be a finite nonnegative number.")
        try:
            numeric_days = float(days)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "days_since_last_component must be a finite nonnegative number."
            ) from error
        if not math.isfinite(numeric_days) or numeric_days < 0:
            raise ValueError("days_since_last_component must be a finite nonnegative number.")
        recency_available = True

    return 0.25 * (history + component + recency_available + similar)


def _jdt_count_indicator(evidence: dict, field: str) -> bool:
    value = evidence.get(field)
    if value is None:
        return False
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite nonnegative integer.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a finite nonnegative integer.") from error
    if not math.isfinite(numeric) or numeric < 0 or not numeric.is_integer():
        raise ValueError(f"{field} must be a finite nonnegative integer.")
    return numeric > 0
