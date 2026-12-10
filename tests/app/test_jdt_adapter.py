"""Focused request and real-model adapter tests for the additive JDT path."""

import ast
import inspect
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

import src.app.jdt_adapter as adapter
from src.app.jdt_registry import load_default_jdt_registry


def valid_request(**overrides):
    values = {
        "product": "JDT",
        "component": "Core",
        "title": "Formatter fails for nested annotations",
        "description": "The formatter raises an exception on this input.",
        "severity": "major",
        "priority": "P2",
    }
    values.update(overrides)
    return values


def test_valid_jdt_request_uses_canonical_verified_values():
    request = adapter.validate_jdt_request(valid_request())

    assert request.product == "JDT"
    assert request.component == "Core"
    assert request.severity == "major"
    assert request.priority == "P2"


def test_jdt_request_normalizes_only_case_for_verified_values():
    request = adapter.validate_jdt_request(
        valid_request(product="jDt", component="aPt", severity="ENHANCEMENT", priority="p5")
    )

    assert request.product == "JDT"
    assert request.component == "APT"
    assert request.severity == "enhancement"
    assert request.priority == "P5"


def test_jdt_request_accepts_unknown_optional_severity_and_priority():
    request = adapter.validate_jdt_request(valid_request(severity="unknown", priority="unknown"))

    assert request.component == "Core"
    assert request.severity == "Unknown"
    assert request.priority == "Unknown"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("product", "CDT"),
        ("component", "compiler"),
        ("severity", "urgent"),
        ("priority", "P6"),
    ],
)
def test_jdt_request_rejects_unverified_categories(field, value):
    with pytest.raises(ValidationError):
        adapter.validate_jdt_request(valid_request(**{field: value}))


def test_public_request_rejects_user_supplied_prediction_timestamp():
    with pytest.raises(ValidationError, match="prediction_timestamp"):
        adapter.validate_jdt_request(
            valid_request(prediction_timestamp="2020-01-01T00:00:00Z")
        )


def test_public_timestamp_is_server_generated_and_timezone_aware(monkeypatch):
    fixed_now = datetime(2026, 11, 28, 10, 30, tzinfo=timezone.utc)
    monkeypatch.setattr(adapter, "_utc_now", lambda: fixed_now)

    timestamp = adapter._server_prediction_timestamp()

    assert timestamp == fixed_now
    assert timestamp.tzinfo is timezone.utc


@pytest.mark.parametrize("value", ["not-a-time", "2024-01-01T12:00:00"])
def test_internal_evaluation_timestamp_rejects_invalid_or_timezone_naive(value):
    with pytest.raises(ValueError):
        adapter._parse_internal_timestamp(value)


def test_internal_evaluation_timestamp_rejects_future_time():
    future = datetime.now(timezone.utc).replace(year=datetime.now(timezone.utc).year + 1)

    with pytest.raises(ValueError, match="future"):
        adapter._parse_internal_timestamp(future)


def test_internal_evaluation_timestamp_normalizes_aware_values_to_utc():
    parsed = adapter._parse_internal_timestamp("2020-01-01T05:30:00+05:30")

    assert parsed == datetime(2020, 1, 1, 0, 0, tzinfo=timezone.utc)
    assert parsed.tzinfo is timezone.utc


def test_real_phase4_recommendations_use_all_verified_candidates_and_preserve_output(monkeypatch):
    registry = load_default_jdt_registry()
    real_recommender = adapter.recommend_developers
    observed = {}

    def record_real_call(bug_report, *, top_k, candidates):
        observed["bug_report"] = dict(bug_report)
        observed["top_k"] = top_k
        observed["candidates"] = tuple(candidates)
        result = real_recommender(bug_report, top_k=top_k, candidates=candidates)
        observed["raw_result"] = result
        return result

    monkeypatch.setattr(adapter, "recommend_developers", record_real_call)
    result = adapter.recommend_jdt(valid_request(), top_k=79)
    raw_rows = observed["raw_result"]["recommendations"]
    result_rows = result["recommendations"]

    assert observed["top_k"] == 79
    assert observed["candidates"] == registry.candidate_developer_ids
    assert len(observed["candidates"]) == 79
    assert len(result_rows) == 79
    assert [row["developer_id"] for row in result_rows] == [
        row["developer_id"] for row in raw_rows
    ]
    assert all(row["developer_id"] in registry.profiles for row in result_rows)
    assert [row["rank"] for row in result_rows] == list(range(1, 80))

    for adapted, original in zip(result_rows, raw_rows, strict=True):
        assert adapted == original
        assert adapted["ml_score"] == original["ml_score"]
        assert adapted["ml_score_type"] == adapter.ML_SCORE_TYPE
        assert adapted["model_contribution"] == original["model_contribution"]
        assert adapted["evidence"] == original["evidence"]
        assert adapted["explanations"] == original["explanations"]

    assert result["recommendation_source"] == adapter.RECOMMENDATION_SOURCE
    assert result["candidate_count"] == 79
    assert result["similar_bugs"] == []
    assert result["prediction_timestamp"] == observed["bug_report"]["prediction_timestamp"]
    assert "prediction_timestamp" not in valid_request()


def test_phase4_accepts_unknown_optional_severity_and_priority():
    result = adapter.recommend_jdt(
        valid_request(severity="unknown", priority="unknown"),
        top_k=1,
    )

    assert result["candidate_count"] == 79
    assert len(result["recommendations"]) == 1
    assert result["recommendations"][0]["rank"] == 1


def test_adapter_has_no_legacy_database_similarity_or_member3_imports():
    source = inspect.getsource(adapter)
    imports = {
        node.module
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom)
    }

    assert "src.app.db" not in imports
    assert "src.bugsim.similarity" not in imports
    assert "src.ml.recommender" not in imports
    assert "src.scoring.engine" not in imports
    assert "ml_model.developer_recommender" in imports


def test_adapter_paths_point_to_saved_phase4_model_and_training_history():
    from src.app.jdt_registry import DEFAULT_HISTORY_PATH, DEFAULT_MODEL_PATH

    project_root = Path(__file__).resolve().parents[2]
    assert DEFAULT_MODEL_PATH == project_root / "models" / "jdt_phase4" / "combined_linear_svm.joblib"
    assert DEFAULT_HISTORY_PATH == project_root / "data" / "processed" / "jdt_known_entry_train.csv"
