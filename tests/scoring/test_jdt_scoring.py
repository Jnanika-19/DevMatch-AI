"""JDT scoring tests use real Phase 4 recommendations and the verified roster."""

from copy import deepcopy

import pytest

from src.app.jdt_adapter import recommend_jdt
from src.scoring.confidence import JDT_EVIDENCE_SUPPORT_TYPE, jdt_evidence_support
from src.scoring.engine import (
    JDT_RANK_UTILITY_TYPE,
    final_rank_jdt,
)


@pytest.fixture(scope="module")
def member2_candidates():
    result = recommend_jdt(
        {
            "product": "JDT",
            "component": "Core",
            "title": "Formatter fails for nested annotations",
            "description": "The formatter raises an exception on this input.",
            "severity": "major",
            "priority": "P2",
        },
        top_k=79,
    )
    assert result["candidate_count"] == 79
    assert len(result["recommendations"]) == 79
    return deepcopy(result["recommendations"])


def test_jdt_rank_utility_for_first_second_and_last(member2_candidates):
    ranked = final_rank_jdt(member2_candidates, top_k=79)

    assert ranked[0]["rank_utility"] == pytest.approx(1.0)
    assert ranked[1]["rank_utility"] == pytest.approx(1.0 - 1.0 / 78.0)
    assert ranked[78]["rank_utility"] == pytest.approx(0.0)
    assert all(item["rank_utility_type"] == JDT_RANK_UTILITY_TYPE for item in ranked)


def test_jdt_scoring_preserves_member2_order_and_evidence(member2_candidates):
    ranked = final_rank_jdt(member2_candidates, top_k=79)

    assert [item["developer_id"] for item in ranked] == [
        item["developer_id"] for item in member2_candidates
    ]
    assert [item["rank"] for item in ranked] == list(range(1, 80))
    for source, scored in zip(member2_candidates, ranked, strict=True):
        assert scored["ml_score"] == source["ml_score"]
        assert scored["ml_score_type"] == source["ml_score_type"]
        assert scored["model_contribution"] == source["model_contribution"]
        assert scored["member2_evidence"] == source["evidence"]
        assert scored["explanations"] == source["explanations"]
        assert scored["final_score_type"] == JDT_RANK_UTILITY_TYPE


def test_jdt_ranking_and_confidence_are_invariant_to_margin_scale(member2_candidates):
    baseline = final_rank_jdt(member2_candidates, top_k=79)
    rescaled_candidates = deepcopy(member2_candidates)
    for candidate in rescaled_candidates:
        candidate["ml_score"] = candidate["ml_score"] * 101.0 + 37.0

    rescaled = final_rank_jdt(rescaled_candidates, top_k=79)

    assert [item["developer_id"] for item in rescaled] == [
        item["developer_id"] for item in baseline
    ]
    assert [item["final_score"] for item in rescaled] == [
        item["final_score"] for item in baseline
    ]
    assert [item["confidence"] for item in rescaled] == [
        item["confidence"] for item in baseline
    ]


def test_jdt_expertise_recency_and_similarity_are_diagnostic_only(member2_candidates):
    baseline = final_rank_jdt(member2_candidates, top_k=79)
    changed_candidates = deepcopy(member2_candidates)
    for candidate in changed_candidates:
        candidate["expertise_score"] = 0.0
        candidate["recency_score"] = 1.0
        candidate["similar_bug_experience_score"] = 0.0
        candidate["evidence"]["verified_component_assignment_count"] = 0
        candidate["evidence"]["days_since_last_component"] = None
        candidate["evidence"]["similar_bug_count"] = 0

    changed = final_rank_jdt(changed_candidates, top_k=79)

    assert [item["developer_id"] for item in changed] == [
        item["developer_id"] for item in baseline
    ]
    assert [item["final_score"] for item in changed] == [
        item["final_score"] for item in baseline
    ]
    assert changed[0]["components"]["expertise"] == 0.0
    assert changed[0]["components"]["recency"] == 1.0
    assert changed[0]["components"]["similar_bug"] == 0.0


def test_jdt_confidence_formula_and_missing_evidence_behavior(member2_candidates):
    candidates = deepcopy(member2_candidates)
    candidates[0]["evidence"] = {
        "historical_verified_bug_count": 3,
        "verified_component_assignment_count": 2,
        "days_since_last_component": 25.0,
        "similar_bug_count": 1,
    }
    candidates[1]["evidence"] = {
        "historical_verified_bug_count": 5,
        "verified_component_assignment_count": 0,
        "days_since_last_component": None,
        "similar_bug_count": 0,
    }
    candidates[2].pop("evidence")

    ranked = final_rank_jdt(candidates, top_k=3)

    assert ranked[0]["confidence"] == pytest.approx(1.0)
    assert ranked[1]["confidence"] == pytest.approx(0.25)
    assert ranked[2]["confidence"] == pytest.approx(0.0)
    assert all(item["confidence_type"] == JDT_EVIDENCE_SUPPORT_TYPE for item in ranked)
    assert jdt_evidence_support({}) == pytest.approx(0.0)


def test_jdt_confidence_rejects_invalid_present_evidence():
    with pytest.raises(ValueError, match="historical_verified_bug_count"):
        jdt_evidence_support({"historical_verified_bug_count": -1})
    with pytest.raises(ValueError, match="days_since_last_component"):
        jdt_evidence_support({"days_since_last_component": float("inf")})


def test_jdt_distinguishes_true_cold_start_from_no_component_history(member2_candidates):
    candidates = deepcopy(member2_candidates)
    candidates[0]["evidence"] = {
        "historical_verified_bug_count": 0,
        "verified_component_assignment_count": 0,
        "days_since_last_component": None,
        "similar_bug_count": 0,
    }
    candidates[1]["evidence"] = {
        "historical_verified_bug_count": 4,
        "verified_component_assignment_count": 0,
        "days_since_last_component": None,
        "similar_bug_count": 0,
    }

    ranked = final_rank_jdt(candidates, top_k=2)

    assert ranked[0]["candidate_history_status"] == "cold_start"
    assert ranked[1]["candidate_history_status"] == "no_component_history"
    assert ranked[0]["status"] == "manual_review"
    assert ranked[1]["status"] == "manual_review"


def test_jdt_workload_is_always_unknown_and_does_not_reorder(member2_candidates):
    ranked = final_rank_jdt(member2_candidates, top_k=79)

    assert [item["developer_id"] for item in ranked] == [
        item["developer_id"] for item in member2_candidates
    ]
    assert all(item["components"]["workload"] is None for item in ranked)
    assert all(item["workload_status"] == "unknown" for item in ranked)
    assert all(item["feature_evidence"]["workload_status"] == "unknown" for item in ranked)


def test_jdt_scoring_requires_complete_ranked_roster_before_top_k(member2_candidates):
    with pytest.raises(ValueError, match="requires all 79"):
        final_rank_jdt(member2_candidates[:-1], top_k=5)

    ranked = final_rank_jdt(member2_candidates, top_k=5)
    assert len(ranked) == 5
    assert [item["rank"] for item in ranked] == [1, 2, 3, 4, 5]

