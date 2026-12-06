"""Comprehensive integration tests validating the Four Research Gaps.

Gap 1: Changing Developer Expertise (time decay, recency weighting, component expertise).
Gap 2: Recent Activity and Workload (open bugs, workload penalty, inactivity categorization).
Gap 3: Limited Historical Information (cold-start detection, fallbacks, description similarity).
Gap 4: Limited Recommendation Transparency (explainable scores, synthesized dynamic explanations).
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
import pytest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.app.explain import synthesize_explanation, explanations
from src.app.main import app
from src.app.pipeline import run_pipeline
from src.ml.profiles import _calculate_temporal_count, build_profiles
from src.ml.recommender import recommend
from src.scoring.cold_start import cold_start
from src.scoring.engine import final_rank
from src.scoring.recency import activity_category, recency
from src.scoring.workload import workload_category, workload_factor


# --------------------------------------------------------------------------
# Gap 1: Changing Developer Expertise
# --------------------------------------------------------------------------
def test_gap1_temporal_expertise_decay():
    """Verify that recent bug fixes receive higher temporal weight than older fixes."""
    ref = pd.Timestamp("2026-01-01T00:00:00Z")
    
    # Dev A fixed 3 bugs recently (10, 20, 30 days before ref)
    recent_group = pd.DataFrame({
        "bug_id": [1, 2, 3],
        "created_at": ["2025-12-01T00:00:00Z", "2025-12-10T00:00:00Z", "2025-12-20T00:00:00Z"],
        "resolved_at": ["2025-12-02T00:00:00Z", "2025-12-11T00:00:00Z", "2025-12-21T00:00:00Z"],
    })
    
    # Dev B fixed 5 bugs long ago (400, 500, 600, 700, 800 days before ref)
    ancient_group = pd.DataFrame({
        "bug_id": [4, 5, 6, 7, 8],
        "created_at": ["2023-01-01T00:00:00Z", "2023-04-01T00:00:00Z", "2023-07-01T00:00:00Z",
                       "2023-10-01T00:00:00Z", "2024-01-01T00:00:00Z"],
        "resolved_at": ["2023-01-02T00:00:00Z", "2023-04-02T00:00:00Z", "2023-07-02T00:00:00Z",
                        "2023-10-02T00:00:00Z", "2024-01-02T00:00:00Z"],
    })
    
    recent_weight = _calculate_temporal_count(recent_group, ref_time=ref, decay_days=180.0)
    ancient_weight = _calculate_temporal_count(ancient_group, ref_time=ref, decay_days=180.0)
    
    # Recent developer must have higher temporal score despite fewer raw bugs
    assert recent_weight > ancient_weight
    assert recent_weight > 2.5  # near 3.0 due to recency
    assert ancient_weight < 0.8  # heavily decayed


# --------------------------------------------------------------------------
# Gap 2: Recent Activity and Workload
# --------------------------------------------------------------------------
def test_gap2_workload_penalties_and_unknown_handling():
    """Verify excessive workload penalization and documented neutral unknown handling."""
    # Light workload (0 bugs) -> factor 1.0
    factor_0, status_0 = workload_factor(0)
    assert factor_0 == pytest.approx(1.0)
    assert workload_category(0) == "light"

    # Moderate workload (5 bugs) -> factor = 1 / (1 + 0.5) = 0.6667
    factor_5, status_5 = workload_factor(5)
    assert factor_5 == pytest.approx(2 / 3)
    assert workload_category(5) == "manageable"

    # Heavy / excessive workload (30 bugs with capacity 10) -> factor = 1 / (1 + 3.0) = 0.25
    factor_30, status_30 = workload_factor(30)
    assert factor_30 == pytest.approx(0.25)
    assert workload_category(30) == "excessive"

    # Unknown workload -> explicit neutral 0.80, status="unknown"
    factor_none, status_none = workload_factor(None)
    assert factor_none == pytest.approx(0.80)
    assert status_none == "unknown"
    assert workload_category(None) == "unknown"


def test_gap2_activity_categorization():
    """Verify that inactivity or outdated contributions are identified."""
    assert activity_category(10) == "very_recent"
    assert activity_category(60) == "recent"
    assert activity_category(120) == "moderate"
    assert activity_category(250) == "low"
    assert activity_category(500) == "inactive_outdated"
    assert activity_category(None) == "missing"


# --------------------------------------------------------------------------
# Gap 3: Limited Historical Information (Cold Start)
# --------------------------------------------------------------------------
def test_gap3_cold_start_fallback_mechanisms():
    """Verify fallback recommendations for low-history and zero-history developers."""
    # 0 resolved bugs, but high description similarity (TF-IDF) -> fallback used, no crash
    res_sim = cold_start(0, "platform", "ui", tfidf_sim=0.35)
    assert res_sim["cold_start_flag"] is True
    assert res_sim["manual_review"] is False
    assert "description_similarity" in res_sim["fallbacks_used"]
    assert res_sim["expertise_score"] > 0.30

    # 0 resolved bugs and NO signals -> manual review required, score 0
    res_none = cold_start(0, "platform", "ui", tfidf_sim=0.0, similar_bug_max_sim=0.0)
    assert res_none["cold_start_flag"] is True
    assert res_none["manual_review"] is True
    assert res_none["expertise_score"] == 0.0

    # Code owner fallback
    res_owner = cold_start(1, "platform", "ui", code_owners={"platform\u241fui": ["alice"]})
    assert "code_ownership" in res_owner["fallbacks_used"]
    assert res_owner["manual_review"] is False


def test_gap3_ranking_with_unseen_candidate_developer():
    """Verify final_rank handles developers without training history without crashing."""
    candidates = [
        {"developer_id": "cold_start_dev@example.org", "relevance_score": 0.0,
         "feature_evidence": {
             "total_resolved": 0, "component_resolved_count": 0, "product_resolved_count": 0,
             "tfidf_sim": 0.40, "similar_bug_hits": 0, "similar_bug_max_sim": 0.0,
             "days_since_last": 9999.0
         }}
    ]
    ranked = final_rank(candidates, {"product": "platform", "component": "ui"},
                        similar_bugs=[], workload={"cold_start_dev@example.org": 1})
    assert len(ranked) == 1
    assert ranked[0]["developer_id"] == "cold_start_dev@example.org"
    assert ranked[0]["feature_evidence"]["cold_start_flag"] == 1.0
    assert "description_similarity" in ranked[0]["feature_evidence"]["fallbacks_used"]
    assert ranked[0]["final_score"] > 0.0


# --------------------------------------------------------------------------
# Gap 4: Limited Recommendation Transparency
# --------------------------------------------------------------------------
def test_gap4_synthesized_explanations_from_actual_features():
    """Verify that explanations are dynamically assembled from actual computed metrics."""
    # Established developer with strong component expertise, recent activity, manageable load
    cand_established = {
        "developer_id": "expert@example.org",
        "final_score": 0.85, "confidence": 0.8, "status": "recommended",
        "components": {"expertise": 0.88, "similar_bug": 0.75, "recency": 0.92, "workload": 0.83, "ml": 0.88},
        "feature_evidence": {
            "component_resolved_count": 12, "temporal_component_resolved_count": 8.4,
            "total_resolved": 45, "similar_bug_hits": 3, "similar_bug_max_sim": 0.75,
            "days_since_last_activity": 15, "open_bug_count": 2, "workload_status": "known",
            "cold_start_flag": 0.0, "fallbacks_used": [], "tfidf_sim": 0.32
        }
    }
    exp_est = synthesize_explanation(cand_established, {"component": "ui"})
    assert "strong expertise in component 'ui'" in exp_est
    assert "12 resolved bugs" in exp_est
    assert "previously resolved 3 similar bug(s)" in exp_est
    assert "very recent contributions (15 days ago)" in exp_est
    assert "manageable workload (2 open bugs)" in exp_est

    # Cold start developer with description similarity fallback
    cand_cold = {
        "developer_id": "newbie@example.org",
        "final_score": 0.38, "confidence": 0.2, "status": "manual_review",
        "components": {"expertise": 0.35, "similar_bug": 0.0, "recency": 0.1, "workload": 1.0, "ml": 0.0},
        "feature_evidence": {
            "component_resolved_count": 0, "total_resolved": 0,
            "cold_start_flag": 1.0, "fallbacks_used": ["description_similarity"],
            "tfidf_sim": 0.28, "days_since_last_activity": 9999, "recency_missing": 1.0,
            "open_bug_count": 0, "workload_status": "known"
        }
    }
    exp_cold = synthesize_explanation(cand_cold, {"component": "compiler"})
    assert "cold-start fallback with bug description similarity" in exp_cold
    assert "optimal availability (0 open bugs)" in exp_cold


# --------------------------------------------------------------------------
# End-to-end API test verifying all gap deliverables
# --------------------------------------------------------------------------
def test_end_to_end_api_recommendation_contains_all_gap_fields():
    """Verify that POST /api/bugs returns all 4 gap fields and synthesized explanations."""
    client = TestClient(app)
    response = client.post("/api/bugs", json={
        "product": "platform",
        "component": "ui",
        "severity": "major",
        "priority": "p1",
        "title": "Application shell freezes on startup in workspace",
        "description": "The workbench UI freezes during initialization when switching workspace."
    })
    assert response.status_code == 200
    data = response.json()
    assert "recommendations" in data
    assert len(data["recommendations"]) > 0

    top = data["recommendations"][0]
    # Check required fields from Gap 4
    assert "developer_id" in top
    assert "name" in top
    assert "final_score" in top
    assert "expertise_score" in top
    assert "recent_activity_score" in top
    assert "workload_score" in top
    assert "bug_similarity_score" in top
    assert "confidence_score" in top
    assert "summary_explanation" in top
    assert len(top["summary_explanation"]) > 10
    assert "This developer is recommended because of" in top["summary_explanation"]
