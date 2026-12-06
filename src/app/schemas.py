"""Pydantic request/response schemas for the public API."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
)
from typing import Literal


class JdtRelatedBugRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=3, max_length=500)
    description: str = Field(default="", max_length=20000)
    component: str | None = Field(default=None, min_length=1, max_length=120)
    source_bug_id: StrictStr | StrictInt | None = None

    @field_validator("source_bug_id")
    @classmethod
    def validate_source_bug_id(cls, value: StrictStr | StrictInt | None) -> StrictStr | StrictInt | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("source_bug_id must be a nonempty string or positive integer.")
        if isinstance(value, int):
            if value <= 0:
                raise ValueError("source_bug_id must be a nonempty string or positive integer.")
            return value
        if not value or len(value) > 120:
            raise ValueError("source_bug_id must be a nonempty string of at most 120 characters.")
        return value


class BugSubmission(BaseModel):
    product: str = Field(min_length=1, max_length=120)
    component: str = Field(min_length=1, max_length=120)
    title: str = Field(min_length=3, max_length=500)
    description: str = Field(default="", max_length=20000)
    severity: str = Field(default="unknown", max_length=80)
    priority: str = Field(default="unknown", max_length=80)


class RecommendationFeedback(BaseModel):
    recommendation_id: int = Field(gt=0)
    developer_id: str = Field(min_length=1, max_length=255)
    action: Literal["accepted", "rejected"]


class ExplanationItem(BaseModel):
    text: str
    feature: str
    value: float


class Recommendation(BaseModel):
    developer_id: str
    final_score: float
    confidence: float
    confidence_type: str | None = None
    evidence_confidence: float | None = None
    cold_start: bool | None = None
    status: str
    components: dict[str, float]
    feature_evidence: dict
    explanations: list[ExplanationItem]
    name: str | None = None
    rank: int | None = None
    expertise_score: float | None = None
    recent_activity_score: float | None = None
    workload_score: float | None = None
    bug_similarity_score: float | None = None
    confidence_score: float | None = None
    summary_explanation: str | None = None
