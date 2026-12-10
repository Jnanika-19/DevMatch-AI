"""Validated JDT request handling and Member 2 Phase 4 adapter.

This module deliberately has no imports from the application database, the legacy
recommender, generic bug-similarity retrieval, or Member 3 scoring code. The JDT
recommender obtains candidate evidence only from its verified training history.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from math import isfinite
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ml_model.developer_recommender import recommend_developers
from src.app.jdt_registry import load_default_jdt_registry


PRODUCT = "JDT"
COMPONENTS = ("APT", "Core", "Debug", "Doc", "Text", "UI")
SEVERITIES = ("blocker", "critical", "enhancement", "major", "minor", "normal", "trivial")
PRIORITIES = ("P1", "P2", "P3", "P4", "P5")
ML_SCORE_TYPE = "uncalibrated Phase 4 LinearSVC decision margin"
RECOMMENDATION_SOURCE = "member2_jdt_phase4"

_COMPONENT_BY_CASEFOLD = {value.casefold(): value for value in COMPONENTS}
_SEVERITY_BY_CASEFOLD = {value.casefold(): value for value in SEVERITIES}
_PRIORITY_BY_CASEFOLD = {value.casefold(): value for value in PRIORITIES}


class JdtBugRequest(BaseModel):
    """Public JDT request schema; callers cannot set a historical timestamp."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    product: str = Field(min_length=1, max_length=120)
    component: str = Field(min_length=1, max_length=120)
    title: str = Field(min_length=3, max_length=500)
    description: str = Field(default="", max_length=20000)
    severity: str = Field(default="Unknown", min_length=1, max_length=80)
    priority: str = Field(default="Unknown", min_length=1, max_length=80)

    @field_validator("product")
    @classmethod
    def canonical_product(cls, value: str) -> str:
        if value.casefold() != PRODUCT.casefold():
            raise ValueError("product must be JDT.")
        return PRODUCT

    @field_validator("component")
    @classmethod
    def canonical_component(cls, value: str) -> str:
        try:
            return _COMPONENT_BY_CASEFOLD[value.casefold()]
        except KeyError as error:
            raise ValueError(
                f"component must be one of: {', '.join(COMPONENTS)}."
            ) from error

    @field_validator("severity")
    @classmethod
    def canonical_severity(cls, value: str) -> str:
        if value.casefold() == "unknown":
            return "Unknown"
        try:
            return _SEVERITY_BY_CASEFOLD[value.casefold()]
        except KeyError as error:
            raise ValueError(
                f"severity must be one of: {', '.join(SEVERITIES)}."
            ) from error

    @field_validator("priority")
    @classmethod
    def canonical_priority(cls, value: str) -> str:
        if value.casefold() == "unknown":
            return "Unknown"
        try:
            return _PRIORITY_BY_CASEFOLD[value.casefold()]
        except KeyError as error:
            raise ValueError(
                f"priority must be one of: {', '.join(PRIORITIES)}."
            ) from error


def validate_jdt_request(value: JdtBugRequest | Mapping[str, object]) -> JdtBugRequest:
    """Validate and canonicalize a public JDT request mapping."""
    if isinstance(value, JdtBugRequest):
        return value
    if not isinstance(value, Mapping):
        raise ValueError("JDT request must be a mapping.")
    return JdtBugRequest.model_validate(dict(value))


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_internal_timestamp(value: datetime | str, *, now: datetime | None = None) -> datetime:
    """Validate an internal evaluation timestamp; never used by the public request model."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        raw = value.strip()
        try:
            parsed = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
        except ValueError as error:
            raise ValueError("Internal prediction timestamp must be valid ISO 8601.") from error
    else:
        raise ValueError("Internal prediction timestamp must be a datetime or ISO 8601 string.")

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Internal prediction timestamp must include a timezone.")
    parsed = parsed.astimezone(timezone.utc)
    current = now if now is not None else _utc_now()
    if current.tzinfo is None or current.utcoffset() is None:
        raise ValueError("Current timestamp must include a timezone.")
    if parsed > current.astimezone(timezone.utc):
        raise ValueError("Prediction timestamp cannot be in the future.")
    return parsed


def _server_prediction_timestamp() -> datetime:
    """Generate a timezone-aware UTC timestamp for a public request."""
    timestamp = _utc_now()
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise RuntimeError("Server clock must provide a timezone-aware timestamp.")
    return timestamp.astimezone(timezone.utc)


def _validate_member2_result(
    member2_result: Mapping[str, Any],
    *,
    candidate_ids: tuple[str, ...],
    top_k: int,
) -> list[dict[str, Any]]:
    """Validate the Member 2 output contract without changing its ordering or evidence."""
    if not isinstance(member2_result, Mapping):
        raise ValueError("Member 2 recommender must return a mapping.")
    raw_recommendations = member2_result.get("recommendations")
    if not isinstance(raw_recommendations, list):
        raise ValueError("Member 2 result must contain a recommendations list.")
    if len(raw_recommendations) > top_k:
        raise ValueError("Member 2 returned more recommendations than requested.")

    allowed = set(candidate_ids)
    seen: set[str] = set()
    preserved: list[dict[str, Any]] = []
    for expected_rank, raw in enumerate(raw_recommendations, start=1):
        if not isinstance(raw, Mapping):
            raise ValueError("Each Member 2 recommendation must be a mapping.")
        developer_id = raw.get("developer_id")
        if not isinstance(developer_id, str) or developer_id not in allowed:
            raise ValueError("Member 2 returned a developer outside the verified JDT roster.")
        if developer_id in seen:
            raise ValueError("Member 2 returned a duplicate developer ID.")
        seen.add(developer_id)
        if raw.get("rank") != expected_rank:
            raise ValueError("Member 2 recommendation list does not preserve sequential rank order.")
        score = raw.get("ml_score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not isfinite(float(score)):
            raise ValueError("Member 2 ml_score must be a finite numeric decision margin.")
        if raw.get("ml_score_type") != ML_SCORE_TYPE:
            raise ValueError("Member 2 ml_score_type is missing or does not identify the uncalibrated margin.")
        if not isinstance(raw.get("evidence"), Mapping):
            raise ValueError("Member 2 recommendation is missing its evidence mapping.")
        if not isinstance(raw.get("explanations"), list):
            raise ValueError("Member 2 recommendation is missing its explanations list.")
        contribution = raw.get("model_contribution")
        if contribution is not None and not isinstance(contribution, Mapping):
            raise ValueError("Member 2 model_contribution must be a mapping or None.")
        preserved.append(deepcopy(dict(raw)))
    return preserved


def _recommend_at(
    request: JdtBugRequest,
    prediction_timestamp: datetime,
    *,
    top_k: int,
) -> dict[str, Any]:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 79:
        raise ValueError("top_k must be an integer from 1 through 79.")

    registry = load_default_jdt_registry()
    if len(registry.candidate_developer_ids) != 79:
        raise ValueError("Verified JDT registry must contain exactly 79 candidates.")

    bug_report = request.model_dump()
    bug_report["created_at"] = _utc_iso(prediction_timestamp)
    bug_report["prediction_timestamp"] = _utc_iso(prediction_timestamp)

    # Passing the complete verified roster scores all 79 candidates. The saved
    # Phase 4 artifact, TF-IDF vectorizer, and training history are loaded by the
    # existing Member 2 recommender; this adapter never fits or retrains them.
    member2_result = recommend_developers(
        bug_report,
        top_k=top_k,
        candidates=registry.candidate_developer_ids,
    )
    recommendations = _validate_member2_result(
        member2_result,
        candidate_ids=registry.candidate_developer_ids,
        top_k=top_k,
    )

    # Start from a deep copy of Member 2's complete result so its structured
    # explanations and any future result fields are retained unchanged.
    result = deepcopy(dict(member2_result))
    result.update(
        {
            "bug": bug_report,
            "created_at": bug_report["created_at"],
            "prediction_timestamp": bug_report["prediction_timestamp"],
            "recommendation_source": RECOMMENDATION_SOURCE,
            "candidate_count": len(registry.candidate_developer_ids),
            "similar_bugs": [],
            "recommendations": recommendations,
        }
    )
    return result


def recommend_jdt(
    request: JdtBugRequest | Mapping[str, object], *, top_k: int = 5
) -> dict[str, Any]:
    """Public JDT inference entry point; timestamp is generated on the server."""
    validated = validate_jdt_request(request)
    timestamp = _server_prediction_timestamp()
    return _recommend_at(validated, timestamp, top_k=top_k)


def recommend_jdt_for_evaluation(
    request: JdtBugRequest | Mapping[str, object],
    prediction_timestamp: datetime | str,
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Internal evaluation-only entry point; not intended for an HTTP route."""
    validated = validate_jdt_request(request)
    timestamp = _parse_internal_timestamp(prediction_timestamp)
    return _recommend_at(validated, timestamp, top_k=top_k)
