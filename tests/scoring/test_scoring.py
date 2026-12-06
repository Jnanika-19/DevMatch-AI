from datetime import datetime, timezone, timedelta

import pytest

from src.scoring.cold_start import cold_start
from src.scoring.confidence import confidence
from src.scoring.engine import final_rank
from src.scoring.recency import recency
from src.scoring.workload import workload_factor
from src.scoring.config import HYBRID_WEIGHTS, WEIGHTS


def test_recency_for_zero_180_365_days_and_missing():
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    assert recency(now.isoformat(), now)[0] == pytest.approx(1.0)
    assert recency((now-timedelta(days=180)).isoformat(), now)[0] == pytest.approx(0.5)
    assert recency((now-timedelta(days=365)).isoformat(), now)[0] == pytest.approx(0.5 ** (365/180))
    assert recency(None, now) == (0.1, True, None)


@pytest.mark.parametrize("count,expected,status", [(None,0.8,"unknown"),(0,1.0,"known"),(10,0.5,"known"),(50,1/6,"known")])
def test_workload(count, expected, status):
    value, actual_status = workload_factor(count)
    assert value == pytest.approx(expected)
    assert actual_status == status


def test_cold_start_fallback_order():
    assert cold_start(3, "p", "c")["cold_start_flag"] is False
    assert cold_start(1, "p", "c", commit_history={"count": 2})["fallbacks_used"] == ["commit_history"]
    owners = {"p\u241fc": ["dev"]}
    assert cold_start(1, "p", "c", code_owners=owners)["fallbacks_used"] == ["code_ownership"]
    assert cold_start(1, "p", "c", component_resolved_count=2)["fallbacks_used"] == ["component_profile"]
    assert cold_start(0, "p", "c")["manual_review"] is True


def test_cold_start_prefers_component_fallback_when_available():
    result = cold_start(1, "p", "c", commit_history={"count": 8},
                        component_resolved_count=2)
    assert result["cold_start_flag"] is True
    assert result["fallbacks_used"] == ["component_profile"]
    assert result["expertise_score"] == pytest.approx(0.2)


def test_confidence_threshold_boundaries_and_insufficient_flag():
    evidence = {"tfidf_sim": 1, "component_resolved_count": 1,
                "product_resolved_count": 1, "similar_bug_hits": 1,
                "similar_bug_max_sim": 1}
    assert confidence(0.6, evidence)[2] == "recommended"
    assert confidence(0.3, evidence)[2] == "low_confidence"
    assert confidence(0.299, evidence)[2] == "manual_review"
    assert confidence(0.9, {})[1:] == (True, "manual_review")


def test_final_rank_weights_order_and_contract():
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)
    candidates = [
        {"developer_id":"a","relevance_score":0.9,"feature_evidence":{"total_resolved":10,"component_resolved_count":8,"product_resolved_count":9,"similar_bug_hits":2,"similar_bug_max_sim":0.7,"tfidf_sim":0.8,"days_since_last":0}},
        {"developer_id":"b","relevance_score":0.2,"feature_evidence":{"total_resolved":10,"component_resolved_count":1,"product_resolved_count":1,"similar_bug_hits":0,"similar_bug_max_sim":0,"tfidf_sim":0.1,"days_since_last":9999}},
    ]
    result = final_rank(candidates, {"product":"p","component":"c"},
                        [{"assignee":"a","similarity":0.7}], {"a":0,"b":10}, now=datetime(2025,1,1,tzinfo=timezone.utc))
    assert result[0]["developer_id"] == "a"
    assert set(result[0]) >= {"developer_id","final_score","confidence","status","components","feature_evidence"}
    assert set(result[0]["components"]) == {"expertise","recency","workload","similar_bug","ml"}
    assert result[1]["feature_evidence"]["open_bug_count"] == 10


def test_confidence_is_normalized_top_two_score_margin_not_probability():
    candidates = [
        {"developer_id": "a", "relevance_score": 0.9,
         "feature_evidence": {"total_resolved": 10, "component_resolved_count": 8,
                              "product_resolved_count": 8, "tfidf_sim": 0.8,
                              "days_since_last": 0}},
        {"developer_id": "b", "relevance_score": 0.1,
         "feature_evidence": {"total_resolved": 10, "component_resolved_count": 1,
                              "product_resolved_count": 1, "tfidf_sim": 0.1,
                              "days_since_last": 180}},
    ]
    result = final_rank(candidates, {"product": "p", "component": "c"}, [],
                        {"a": 0, "b": 5}, top_k=2,
                        now=datetime(2025, 1, 1, tzinfo=timezone.utc))
    expected_margin = result[0]["final_score"] - result[1]["final_score"]
    assert 0.0 <= expected_margin <= 1.0
    assert [item["confidence"] for item in result] == pytest.approx([expected_margin] * 2)
    assert all("not probability" in item["confidence_type"] for item in result)
    assert all(isinstance(item["cold_start"], bool) for item in result)


def test_hybrid_rank_uses_configured_weights_and_separate_expertise():
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    candidates = [
        {"developer_id": "semantic-a", "relevance_score": 0.99,
         "feature_evidence": {
             "semantic_profile_available": 1.0, "semantic_profile_count": 5.0,
             "semantic_similarity": 0.9, "total_resolved": 8.0,
             "component_resolved_count": 4.0, "product_resolved_count": 5.0,
             "temporal_component_resolved_count": 4.0,
             "temporal_product_resolved_count": 5.0, "days_since_last": 0.0,
         }},
        {"developer_id": "expert-b", "relevance_score": 0.01,
         "feature_evidence": {
             "semantic_profile_available": 1.0, "semantic_profile_count": 4.0,
             "semantic_similarity": 0.55, "total_resolved": 8.0,
             "component_resolved_count": 2.0, "product_resolved_count": 3.0,
             "temporal_component_resolved_count": 2.0,
             "temporal_product_resolved_count": 3.0, "days_since_last": 180.0,
         }},
    ]
    result = final_rank(candidates, {"product": "p", "component": "c"}, [],
                        {"semantic-a": 0, "expert-b": 5}, top_k=2, now=now)

    expected_expertise = 0.70 * (4 / 5) + 0.30 * (5 / 10)
    expected_score = (
        HYBRID_WEIGHTS["semantic_similarity"] * 0.9
        + HYBRID_WEIGHTS["expertise"] * expected_expertise
        + HYBRID_WEIGHTS["recency"] * 1.0
        + HYBRID_WEIGHTS["workload"] * 1.0
    )
    assert result[0]["developer_id"] == "semantic-a"
    assert result[0]["components"]["expertise"] == pytest.approx(expected_expertise)
    assert result[0]["components"]["similar_bug"] == pytest.approx(0.9)
    assert result[0]["final_score"] == pytest.approx(expected_score)
    assert set(result[0]["components"]) == {"expertise", "recency", "workload", "similar_bug", "ml"}


def test_hybrid_rank_handles_missing_semantic_history_as_manual_review():
    result = final_rank([{
        "developer_id": "new-developer", "relevance_score": 0.95,
        "feature_evidence": {
            "semantic_profile_available": 0.0, "semantic_profile_count": 0.0,
            "semantic_similarity": 0.0, "total_resolved": 0.0,
            "component_resolved_count": 0.0, "product_resolved_count": 0.0,
            "days_since_last": 9999.0,
        },
    }], {"product": "p", "component": "c"}, [], {"new-developer": None})

    assert result[0]["final_score"] == pytest.approx(
        HYBRID_WEIGHTS["recency"] * 0.1 + HYBRID_WEIGHTS["workload"] * 0.8
    )
    assert result[0]["status"] == "manual_review"
    assert result[0]["components"]["similar_bug"] == 0.0


def test_hybrid_weights_can_be_overridden(monkeypatch):
    for key, value in {"semantic_similarity": 0.4, "expertise": 0.3,
                       "recency": 0.2, "workload": 0.1}.items():
        monkeypatch.setitem(HYBRID_WEIGHTS, key, value)
    result = final_rank([{
        "developer_id": "configurable", "relevance_score": 0.0,
        "feature_evidence": {
            "semantic_profile_available": 1.0, "semantic_profile_count": 2.0,
            "semantic_similarity": 0.6, "total_resolved": 5.0,
            "component_resolved_count": 3.0, "product_resolved_count": 4.0,
            "temporal_component_resolved_count": 3.0,
            "temporal_product_resolved_count": 4.0, "days_since_last": 0.0,
        },
    }], {"product": "p", "component": "c"}, [], {"configurable": 10})
    expertise = 0.70 * (3 / 5) + 0.30 * (4 / 10)
    assert result[0]["final_score"] == pytest.approx(
        0.4 * 0.6 + 0.3 * expertise + 0.2 * 1.0 + 0.1 * 0.5
    )
