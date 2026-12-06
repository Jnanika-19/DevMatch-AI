"""Orchestrate similarity retrieval, ML relevance, scoring, and persistence."""

from __future__ import annotations

from datetime import datetime, timezone

from src.app import db
from src.app.explain import explanations, synthesize_explanation
from src.bugsim.similarity import exclude_query_bug, find_similar
from src.ml.recommender import recommend
from src.scoring.engine import final_rank


def run_pipeline(bug: dict, top_k: int = 5, bug_id: int | None = None,
                 candidates: list[str] | None = None) -> dict:
    with exclude_query_bug(bug_id):
        similar = find_similar(bug.get("title", ""), bug.get("description", ""),
                               bug.get("product"), bug.get("component"), top_k=3)
    with db.connect() as connection:
        names = {row["developer_id"]: row["name"] for row in
                 connection.execute("SELECT developer_id,name FROM developers")}
        # Workload is the live count of currently open application bugs.
        # Initialize known legacy developers at zero, then overlay assigned-open
        # counts. JDT recommendations do not pass through this pipeline.
        workload = {developer_id: 0 for developer_id in names}
        open_counts = connection.execute("""SELECT assignee AS developer_id, COUNT(*) AS open_bug_count
            FROM bugs WHERE assignee IS NOT NULL
            AND UPPER(COALESCE(status, '')) NOT IN ('RESOLVED','VERIFIED','CLOSED')
            GROUP BY assignee""").fetchall()
        workload.update({row["developer_id"]: int(row["open_bug_count"]) for row in open_counts})
    candidate_pool = candidates
    if candidate_pool is None and names:
        candidate_pool = list(names.keys())
    candidate_recs = recommend(bug, similar, top_k=max(20, top_k * 4), candidates=candidate_pool)
    ranked = final_rank(candidate_recs, bug, similar, workload, top_k=top_k)
    workloads = [float(value) for value in workload.values() if value is not None]
    median = sorted(workloads)[len(workloads) // 2] if workloads else None
    recs = []
    for rank, item in enumerate(ranked, start=1):
        evidence = item["feature_evidence"]
        dev_id = item["developer_id"]
        dev_name = names.get(dev_id, dev_id.split("@")[0].replace(".", " ").title())
        item_copy = {**item}
        item_copy["name"] = dev_name
        item_copy["rank"] = rank
        item_copy["expertise_score"] = float(item["components"].get("expertise", 0.0))
        item_copy["recent_activity_score"] = float(item["components"].get("recency", 0.0))
        item_copy["workload_score"] = float(item["components"].get("workload", 0.0))
        item_copy["bug_similarity_score"] = float(item["components"].get("similar_bug", 0.0))
        item_copy["confidence_score"] = float(item.get("confidence", 0.0))
        item_copy["cold_start"] = bool(item.get("cold_start", False))
        item_copy["summary_explanation"] = synthesize_explanation(item_copy, bug)
        item_copy["explanations"] = explanations(evidence, median)
        recs.append(item_copy)
    return {"bug": bug, "similar_bugs": similar, "recommendations": recs,
            "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}
