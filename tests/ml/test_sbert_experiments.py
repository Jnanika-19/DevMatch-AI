import numpy as np
import pandas as pd

from src.ml.sbert_experiments import evaluate_sbert_comparison


def _bugs():
    rows = []
    for index in range(30):
        created = pd.Timestamp("2020-01-01T00:00:00Z") + pd.Timedelta(days=index)
        rows.append({
            "bug_id": index + 1,
            "product": "platform",
            "component": "ui" if index % 2 else "core",
            "severity": "major",
            "priority": "p1",
            "title": "login crash in shared application",
            "description": "shared login crash when opening a workspace",
            "created_at": created.isoformat(),
            "resolved_at": (created + pd.Timedelta(hours=1)).isoformat(),
            "status": "RESOLVED",
            "resolution": "FIXED",
            "assignee": "dev-a" if index % 2 else "dev-b",
        })
    # Created in the train partition, but its resolution is not known at the
    # first test timestamp, so the experiment must exclude this row.
    rows[23]["resolved_at"] = "2020-01-26T00:00:00Z"
    return pd.DataFrame(rows)


def _fake_embeddings(texts):
    vectors = np.zeros((len(texts), 384), dtype=np.float32)
    vectors[:, 0] = 1.0
    return vectors


def _fake_query(*_args):
    vector = np.zeros(384, dtype=np.float32)
    vector[0] = 1.0
    return vector


def test_three_model_comparison_uses_shared_chronological_history(tmp_path):
    report_path = tmp_path / "comparison.md"
    result = evaluate_sbert_comparison(
        _bugs(), report_path=report_path,
        text_embedder=_fake_embeddings, query_embedder=_fake_query,
    )

    assert result["test_boundary"] == "2020-01-25T00:00:00+00:00"
    assert result["history_bug_count_at_test_boundary"] == 23
    assert result["evaluated_bugs"] == 6
    assert set(result["models"]) == {
        "A_tfidf_linearsvc", "B_sbert_cosine", "C_sbert_expertise_recency_workload"
    }
    for metrics in result["models"].values():
        assert set(("precision@1", "precision@5", "recall@5", "mrr", "ndcg@5")) <= set(metrics)
        assert all(0.0 <= metrics[key] <= 1.0 for key in
                   ("precision@1", "precision@5", "recall@5", "mrr", "ndcg@5"))
    assert report_path.exists()
    assert "NDCG@5" in report_path.read_text(encoding="utf-8")
