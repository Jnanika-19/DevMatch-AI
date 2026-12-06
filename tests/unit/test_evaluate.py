import pandas as pd
import pytest

from scripts.evaluate import assignment_ranking_metrics, ranking_markdown, time_based_assignment_evaluation


def test_assignment_ranking_metrics_topk_mrr_precision_recall_and_ndcg():
    metrics = assignment_ranking_metrics(
        ["a", "b", "c"], [["a", "b"], ["a", "b"], []]
    )
    assert metrics["top1"] == pytest.approx(1 / 3)
    assert metrics["top3"] == pytest.approx(2 / 3)
    assert metrics["top5"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx(0.5)
    assert metrics["recall@3"] == pytest.approx(2 / 3)
    assert metrics["ndcg@3"] == pytest.approx((1 + 1 / __import__("math").log2(3)) / 3)


def test_time_based_evaluation_uses_newest_twenty_percent_and_returns_markdown():
    rows = []
    for index in range(40):
        created = pd.Timestamp("2024-01-01T00:00:00Z") + pd.Timedelta(days=index)
        rows.append({
            "bug_id": index + 1,
            "product": "eclipse",
            "component": "ui",
            "severity": "major",
            "priority": "P2",
            "title": f"shared parser issue commonword {index % 3}",
            "description": "shared parser issue commonword repeated description",
            "created_at": created.isoformat(),
            "resolved_at": (created + pd.Timedelta(hours=1)).isoformat(),
            "status": "RESOLVED",
            "assignee": "dev-a" if index % 2 == 0 else "dev-b",
            "resolution": "FIXED",
            "dupe_of": None,
        })
    result = time_based_assignment_evaluation(pd.DataFrame(rows))
    assert result["train_bugs"] == 32
    assert result["test_bugs"] == 8
    assert result["configured_scoring"]["evaluated_bugs"] == 8
    assert result["frequency_baseline"]["evaluated_bugs"] == 8
    rendered = ranking_markdown(result)
    assert "| Configured scoring |" in rendered
    assert "| Frequency baseline |" in rendered
    assert "unknown in this offline evaluation" in rendered
    assert "UNSPECIFIED_DATASET" in rendered
