from datetime import datetime, timezone

import pytest

from src.app import main
from src.bugsim.jdt_related import JdtRelatedIndexUnavailable
from tests.app.test_api import ASGITestClient


REQUEST = {
    "title": "Compiler diagnostic differs for a valid generic method",
    "description": "The compiler reports an incorrect diagnostic.",
    "component": "Core",
    "source_bug_id": "123456",
}


def test_related_bug_api_returns_separate_cosine_and_contextual_scores(monkeypatch):
    captured = {}

    def fake_retrieval(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return [{
            "bug_id": "654321",
            "title": "Related compiler diagnostic",
            "description": "A similar generic method is diagnosed incorrectly.",
            "raw_cosine_similarity": 0.81,
            "contextual_ranking_score": 0.86,
        }]

    def forbidden_recommendation(*_args, **_kwargs):
        pytest.fail("Related-bug retrieval must not invoke developer recommendation.")

    monkeypatch.setattr(main, "find_jdt_related_bugs", fake_retrieval)
    monkeypatch.setattr(main, "recommend_jdt", forbidden_recommendation)
    monkeypatch.setattr(main, "final_rank_jdt", forbidden_recommendation)

    with ASGITestClient(main.app) as client:
        response = client.post("/api/jdt/related-bugs?top_k=4", json=REQUEST)

    assert response.status_code == 200
    payload = response.json()
    assert payload["result_type"] == "related_bugs"
    assert "not a probability" in payload["similarity_type"]
    assert payload["related_bugs"][0]["raw_cosine_similarity"] == 0.81
    assert payload["related_bugs"][0]["contextual_ranking_score"] == 0.86
    assert captured["args"] == (REQUEST["title"], REQUEST["description"])
    assert captured["kwargs"]["component"] == "Core"
    assert captured["kwargs"]["top_k"] == 4
    assert captured["kwargs"]["source_bug_id"] == "123456"
    timestamp = captured["kwargs"]["query_timestamp"]
    assert isinstance(timestamp, datetime)
    assert timestamp.tzinfo == timezone.utc
    assert payload["prediction_timestamp"].endswith("Z")


@pytest.mark.parametrize(
    "error",
    [
        JdtRelatedIndexUnavailable("The JDT related-bug index has not been built."),
        JdtRelatedIndexUnavailable("The JDT training corpus has changed; rebuild the index."),
    ],
)
def test_missing_or_stale_index_returns_service_unavailable(monkeypatch, error):
    def unavailable(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(main, "find_jdt_related_bugs", unavailable)
    with ASGITestClient(main.app) as client:
        response = client.post("/api/jdt/related-bugs", json=REQUEST)

    assert response.status_code == 503
    assert "JDT" in response.json()["detail"]


def test_related_bug_endpoint_requires_authentication(monkeypatch):
    monkeypatch.setattr(main, "find_jdt_related_bugs", lambda *_args, **_kwargs: [])
    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.post("/api/jdt/related-bugs", json=REQUEST)

    assert response.status_code == 401


def test_related_bug_request_rejects_client_supplied_timestamp():
    with ASGITestClient(main.app) as client:
        response = client.post(
            "/api/jdt/related-bugs",
            json={**REQUEST, "query_timestamp": "2020-01-01T00:00:00Z"},
        )

    assert response.status_code == 422
