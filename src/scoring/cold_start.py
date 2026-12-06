"""Cold-start detection and transparent fallback signal selection."""

from src.scoring.config import COLD_START_RESOLVED_THRESHOLD


def cold_start(resolved_count: int, product: str | None, component: str | None,
               commit_history: dict | None = None, code_owners: dict | None = None,
               component_resolved_count: int = 0, tfidf_sim: float = 0.0,
               similar_bug_max_sim: float = 0.0) -> dict:
    if int(resolved_count) >= COLD_START_RESOLVED_THRESHOLD:
        return {"cold_start_flag": False, "expertise_score": None, "fallbacks_used": [],
                "manual_review": False}
    # When verified report history is below the configured threshold, prefer
    # component-level evidence as the fallback requested by the ranker.
    if component_resolved_count > 0:
        return {"cold_start_flag": True,
                "expertise_score": min(0.49, float(component_resolved_count) / 10.0),
                "fallbacks_used": ["component_profile"], "manual_review": False}
    if commit_history and int(commit_history.get("count", 0)) > 0:
        return {"cold_start_flag": True,
                "expertise_score": min(1.0, float(commit_history["count"]) / 10.0),
                "fallbacks_used": ["commit_history"], "manual_review": False}
    key = f"{str(product or '').casefold()}\u241f{str(component or '').casefold()}"
    owners = (code_owners or {}).get(key, [])
    if owners:
        return {"cold_start_flag": True,
                "expertise_score": min(1.0, 0.25 + 0.15 * len(owners)),
                "fallbacks_used": ["code_ownership"], "manual_review": False}
    sim_val = max(float(tfidf_sim or 0.0), float(similar_bug_max_sim or 0.0))
    if sim_val > 0.05:
        return {"cold_start_flag": True,
                "expertise_score": min(0.48, 0.20 + 0.5 * sim_val),
                "fallbacks_used": ["description_similarity"], "manual_review": False}
    return {"cold_start_flag": True, "expertise_score": 0.0,
            "fallbacks_used": [], "manual_review": True}
