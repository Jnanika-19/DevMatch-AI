"""Orchestrate similarity retrieval, ML relevance, scoring, and persistence."""

from __future__ import annotations

from datetime import datetime, timezone

from src.app import db
from src.app.explain import explanations, synthesize_explanation
from src.bugsim.similarity import exclude_query_bug, find_similar
from src.ml.recommender import recommend
from src.scoring.engine import final_rank


GENERAL_RECOMMENDATION_SOURCE = "general_recommender"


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
        item_copy["recommendation_source"] = GENERAL_RECOMMENDATION_SOURCE
        item_copy["synthetic_historical_activity"] = _historical_activity_snapshot(
            dev_id, bug.get("created_at")
        )
        item_copy["recent_activity_history"] = _recent_activity_history(dev_id, bug.get("created_at"))
        item_copy["summary_explanation"] = synthesize_explanation(item_copy, bug)
        item_copy["explanations"] = explanations(evidence, median)
        recs.append(item_copy)
    return {"bug": bug, "similar_bugs": similar,
            "recommendation_source": GENERAL_RECOMMENDATION_SOURCE,
            "recommendations": recs,
            "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}


def _historical_activity_snapshot(developer_id: str, as_of: str | None) -> dict:
    """Return display-only resolution history, without feeding the ranker."""
    if not isinstance(as_of, str) or not as_of.strip():
        return {"last_activity_at": None, "days_since_activity": None}
    try:
        cutoff = datetime.fromisoformat(as_of.strip().replace("Z", "+00:00"))
        if cutoff.tzinfo is None:
            return {"last_activity_at": None, "days_since_activity": None}
    except (TypeError, ValueError):
        return {"last_activity_at": None, "days_since_activity": None}

    with db.connect() as connection:
        row = connection.execute(
            """SELECT COALESCE(NULLIF(resolved_at, ''), created_at) AS activity_at
            FROM bugs
            WHERE assignee = ?
              AND UPPER(COALESCE(status, '')) IN ('RESOLVED','VERIFIED','CLOSED')
              AND COALESCE(NULLIF(resolved_at, ''), created_at) <= ?
            ORDER BY COALESCE(NULLIF(resolved_at, ''), created_at) DESC
            LIMIT 1""",
            (developer_id, cutoff.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")),
        ).fetchone()
    if not row or not row["activity_at"]:
        return {"last_activity_at": None, "days_since_activity": None}
    try:
        activity_at = datetime.fromisoformat(str(row["activity_at"]).replace("Z", "+00:00"))
        if activity_at.tzinfo is None:
            return {"last_activity_at": None, "days_since_activity": None}
        days = max(0.0, (cutoff.astimezone(timezone.utc) - activity_at.astimezone(timezone.utc)).total_seconds() / 86400)
    except (TypeError, ValueError, OverflowError):
        return {"last_activity_at": None, "days_since_activity": None}
    return {
        "last_activity_at": activity_at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "days_since_activity": float(days),
    }


def _recent_activity_history(developer_id: str, as_of: str | None) -> dict:
    """Display-only dataset history for candidate cards; never used by ranking."""
    summary = _historical_activity_snapshot(developer_id, as_of)
    try:
        cutoff = datetime.fromisoformat(str(as_of).strip().replace("Z", "+00:00")).astimezone(timezone.utc)
    except (TypeError, ValueError, AttributeError):
        cutoff = None
    if not summary["last_activity_at"]:
        total = 0
        if cutoff:
            with db.connect() as connection:
                row = connection.execute(
                    """SELECT COUNT(*) FROM bugs WHERE assignee=?
                    AND UPPER(COALESCE(status,'')) IN ('RESOLVED','VERIFIED','CLOSED')
                    AND created_at <= ?""",
                    (developer_id, cutoff.isoformat().replace("+00:00", "Z")),
                ).fetchone()
                total = int(row[0] or 0)
        return {"recent_resolved_bugs": [], "resolved_last_30_days": 0, "resolved_last_90_days": 0,
                "total_resolved_bugs": total}
    if cutoff is None:
        return {"recent_resolved_bugs": [], "resolved_last_30_days": 0, "resolved_last_90_days": 0,
                "total_resolved_bugs": 0}
    with db.connect() as connection:
        rows = connection.execute(
            """SELECT bug_id, product, component, title,
                    COALESCE(NULLIF(resolved_at, ''), created_at) AS activity_at
            FROM bugs WHERE assignee = ?
              AND UPPER(COALESCE(status, '')) IN ('RESOLVED','VERIFIED','CLOSED')
              AND COALESCE(NULLIF(resolved_at, ''), created_at) <= ?
            ORDER BY COALESCE(NULLIF(resolved_at, ''), created_at) DESC LIMIT 5""",
            (developer_id, cutoff.isoformat().replace("+00:00", "Z")),
        ).fetchall()
        counts = connection.execute(
            """SELECT COUNT(*) AS total,
                SUM(CASE WHEN julianday(?) - julianday(COALESCE(NULLIF(resolved_at, ''), created_at)) <= 30 THEN 1 ELSE 0 END) AS last_30,
                SUM(CASE WHEN julianday(?) - julianday(COALESCE(NULLIF(resolved_at, ''), created_at)) <= 90 THEN 1 ELSE 0 END) AS last_90
            FROM bugs WHERE assignee = ?
              AND UPPER(COALESCE(status, '')) IN ('RESOLVED','VERIFIED','CLOSED')
              AND COALESCE(NULLIF(resolved_at, ''), created_at) <= ?""",
            (cutoff.isoformat().replace("+00:00", "Z"), cutoff.isoformat().replace("+00:00", "Z"),
             developer_id, cutoff.isoformat().replace("+00:00", "Z")),
        ).fetchone()
    recent = []
    for row in rows:
        try:
            activity = datetime.fromisoformat(str(row["activity_at"]).replace("Z", "+00:00"))
            if activity.tzinfo is None:
                continue
            days = max(0.0, (cutoff - activity.astimezone(timezone.utc)).total_seconds() / 86400)
        except (TypeError, ValueError, OverflowError):
            continue
        recent.append({
            "bug_id": row["bug_id"], "title": row["title"], "product": row["product"],
            "component": row["component"],
            "resolved_at": activity.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "days_since_resolution": float(days),
        })
    return {"recent_resolved_bugs": recent,
            "resolved_last_30_days": int(counts["last_30"] or 0),
            "resolved_last_90_days": int(counts["last_90"] or 0),
            "total_resolved_bugs": int(counts["total"] or 0)}
