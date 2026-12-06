"""Leakage-aware chronological comparison of TF-IDF and SBERT rankers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from src.bugsim.sbert_similarity import _bug_text, cosine_similarity_matrix, embed_texts
from src.ml.model import ranking_metrics, time_split
from src.ml.profiles import resolved_history_as_of
from src.scoring.config import SEMANTIC_MIN_HISTORY
from src.scoring.engine import final_rank

RESOLVED = {"RESOLVED", "VERIFIED", "CLOSED"}
RECENCY_DECAY_DAYS = 180.0


def _event_times(bugs: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(
        bugs["resolved_at"].fillna(bugs["created_at"]), utc=True, errors="coerce"
    )


def _report_metrics(actuals: list[str], rankings: list[list[str]]) -> dict:
    metrics = ranking_metrics(actuals, rankings, ks=(1, 5))
    discounts = []
    for actual, ranking in zip(actuals, rankings):
        try:
            position = ranking.index(actual) + 1
        except ValueError:
            discounts.append(0.0)
        else:
            discounts.append(1.0 / math.log2(position + 1) if position <= 5 else 0.0)
    metrics["ndcg@5"] = float(np.mean(discounts)) if discounts else 0.0
    return metrics


def _rank_svc(model: LinearSVC, vectorizer: TfidfVectorizer, bug: dict) -> list[str]:
    query = vectorizer.transform([_bug_text(
        bug.get("title"), bug.get("description"), bug.get("component")
    )])
    decision = np.asarray(model.decision_function(query)).reshape(-1)
    classes = [str(value) for value in model.classes_]
    if len(classes) == 2:
        scores = {classes[0]: -float(decision[0]), classes[1]: float(decision[0])}
    else:
        scores = {developer: float(score)
                  for developer, score in zip(classes, decision)}
    return sorted(classes, key=lambda developer: (-scores[developer], developer))


def evaluate_sbert_comparison(
    bugs: pd.DataFrame,
    *,
    report_path: str | Path | None = None,
    text_embedder=embed_texts,
    query_embedder=None,
) -> dict:
    """Evaluate Model A/B/C on one shared chronological held-out partition.

    Model A is TF-IDF + LinearSVC. Model B ranks developers by their highest
    historical SBERT cosine score. Model C feeds SBERT semantic expertise,
    resolved history, recency, and unknown-workload evidence through the
    existing ``final_rank`` scorer.
    """
    train, test = time_split(bugs)
    test = test[test["status"].astype(str).str.upper().isin(RESOLVED)
                & test["assignee"].notna()].copy()
    if test.empty:
        raise ValueError("The chronological test partition contains no resolved assigned bugs")
    cutoff = pd.to_datetime(test["created_at"], utc=True, errors="coerce").min()
    if pd.isna(cutoff):
        raise ValueError("Test bugs require valid creation timestamps")

    history = resolved_history_as_of(train, cutoff).reset_index(drop=True)
    if history.empty or history["assignee"].nunique() < 2:
        raise ValueError("At least two developers must have resolved bugs before the test boundary")

    history_texts = [
        _bug_text(row.get("title"), row.get("description"), row.get("component"))
        for _, row in history.iterrows()
    ]
    history_embeddings = np.asarray(text_embedder(history_texts), dtype=np.float32)
    if history_embeddings.shape != (len(history), 384):
        raise ValueError(
            f"History embedder returned {history_embeddings.shape}; expected ({len(history)}, 384)"
        )
    event_times = _event_times(history)
    workload = {developer: None for developer in history["assignee"].astype(str).unique()}
    test = test.sort_values("created_at").reset_index(drop=True)
    if query_embedder is None:
        query_embeddings = np.asarray(text_embedder([
            _bug_text(row.get("title"), row.get("description"), row.get("component"))
            for _, row in test.iterrows()
        ]), dtype=np.float32)
    else:
        query_embeddings = np.stack([
            np.asarray(query_embedder(
                row.get("title"), row.get("description"), str(row.get("component") or "")
            ), dtype=np.float32)
            for _, row in test.iterrows()
        ])
    if query_embeddings.shape != (len(test), 384):
        raise ValueError(
            f"Query embedder returned {query_embeddings.shape}; expected ({len(test)}, 384)"
        )

    actuals: list[str] = []
    rank_a: list[list[str]] = []
    rank_b: list[list[str]] = []
    rank_c: list[list[str]] = []
    for query_index, test_row in test.iterrows():
        bug = test_row.to_dict()
        actual = str(bug["assignee"])
        query_time = pd.to_datetime(bug["created_at"], utc=True, errors="coerce")
        earlier = (event_times < query_time).fillna(False).to_numpy()
        if not earlier.any():
            continue
        available = history.loc[earlier].reset_index(drop=True)
        available_embeddings = history_embeddings[earlier]
        query_vector = query_embeddings[query_index]
        similarities = cosine_similarity_matrix(query_vector, available_embeddings)
        developers = sorted(available["assignee"].astype(str).unique())
        if actual not in developers or len(developers) < 2:
            continue

        # Refit Model A at each prediction time. This prevents a later test
        # query from learning assignments resolved after an earlier test bug.
        available_texts = [
            _bug_text(row.get("title"), row.get("description"), row.get("component"))
            for _, row in available.iterrows()
        ]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        X_train = vectorizer.fit_transform(available_texts)
        svc = LinearSVC(class_weight="balanced", random_state=42)
        svc.fit(X_train, available["assignee"].astype(str).to_numpy())

        by_developer: dict[str, list[int]] = {
            developer: np.flatnonzero(
                available["assignee"].astype(str).eq(developer).to_numpy()
            ).tolist()
            for developer in developers
        }
        semantic_scores = {
            developer: (float(np.max(similarities[indices]))
                        if len(indices) >= SEMANTIC_MIN_HISTORY else 0.0)
            for developer, indices in by_developer.items()
        }
        model_b = sorted(developers, key=lambda dev: (-semantic_scores[dev], dev))

        sim_order = np.argsort(similarities)[::-1][:10]
        similar_bugs = []
        for index in sim_order:
            row = available.iloc[int(index)]
            similar_bugs.append({
                "bug_id": int(row.get("bug_id", -1)),
                "title": str(row.get("title") or ""),
                "assignee": row.get("assignee"),
                "component": row.get("component"),
                "product": row.get("product"),
                "resolved_at": row.get("resolved_at"),
                "similarity": float(similarities[index]),
            })

        candidates = []
        for developer in developers:
            positions = by_developer[developer]
            dev_rows = available.iloc[positions]
            product = str(bug.get("product") or "unknown").casefold()
            component = str(bug.get("component") or "unknown").casefold()
            dev_products = dev_rows["product"].fillna("unknown").astype(str).str.casefold()
            dev_components = dev_rows["component"].fillna("unknown").astype(str).str.casefold()
            component_mask = dev_products.eq(product) & dev_components.eq(component)
            product_mask = dev_products.eq(product)
            timestamps = event_times.iloc[np.flatnonzero(earlier)[positions]]
            ages = np.maximum(
                0.0,
                (query_time - timestamps).dt.total_seconds().to_numpy() / 86400.0,
            )
            last_days = float(np.min(ages)) if len(ages) else 9999.0
            component_temporal = float(np.exp(-ages[component_mask.to_numpy()]
                                              / RECENCY_DECAY_DAYS).sum())
            temporal_total = float(np.exp(-ages / RECENCY_DECAY_DAYS).sum())
            evidence = {
                "tfidf_sim": 0.0,
                "semantic_similarity": semantic_scores[developer],
                "semantic_profile_count": float(len(dev_rows)),
                "semantic_profile_available": float(
                    len(dev_rows) >= SEMANTIC_MIN_HISTORY
                ),
                "component_resolved_count": float(component_mask.sum()),
                "product_resolved_count": float(product_mask.sum()),
                "total_resolved": float(len(dev_rows)),
                "temporal_component_resolved_count": component_temporal,
                "temporal_total_resolved": temporal_total,
                "days_since_last": last_days,
                "recency_decay_days": RECENCY_DECAY_DAYS,
            }
            candidates.append({
                "developer_id": developer,
                "relevance_score": semantic_scores[developer],
                "feature_evidence": evidence,
            })
        model_c = final_rank(candidates, bug, similar_bugs, workload,
                             top_k=len(developers), now=query_time.to_pydatetime())

        actuals.append(actual)
        rank_a.append(_rank_svc(svc, vectorizer, bug))
        rank_b.append(model_b)
        rank_c.append([item["developer_id"] for item in model_c])

    if not actuals:
        raise ValueError("No chronological test bugs had an eligible historical developer")
    results = {
        "dataset_label": str(bugs.attrs.get("dataset_label", "UNKNOWN")),
        "train_bug_count": int(len(train)),
        "test_bug_count": int(len(test)),
        "history_bug_count_at_test_boundary": int(len(history)),
        "test_boundary": cutoff.isoformat(),
        "evaluated_bugs": len(actuals),
        "workload_note": "Unknown: historical assignment timestamps are unavailable.",
        "models": {
            "A_tfidf_linearsvc": _report_metrics(actuals, rank_a),
            "B_sbert_cosine": _report_metrics(actuals, rank_b),
            "C_sbert_expertise_recency_workload": _report_metrics(actuals, rank_c),
        },
    }
    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Chronological SBERT Model Comparison", "",
            f"Dataset label: **{results['dataset_label']}**.",
            f"Test boundary: `{results['test_boundary']}`.",
            f"Evaluated bugs: {results['evaluated_bugs']} of {results['test_bug_count']} test bugs.",
            f"Training bugs: {results['train_bug_count']}; eligible resolved history at test boundary: {results['history_bug_count_at_test_boundary']}.",
            results["workload_note"], "",
            "| Model | Precision@1 | Precision@5 | Recall@5 | MRR | NDCG@5 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, metrics in results["models"].items():
            lines.append(
                f"| {name} | {metrics['precision@1']:.4f} | {metrics['precision@5']:.4f} | "
                f"{metrics['recall@5']:.4f} | {metrics['mrr']:.4f} | {metrics['ndcg@5']:.4f} |"
            )
        lines.extend(["", "All histories and text vocabularies use only resolutions known before the test boundary. No evaluation result is inferred from training data."])
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return results
