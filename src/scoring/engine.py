"""Combine expertise, similar-bug evidence, recency and workload."""

from __future__ import annotations

import math
from copy import deepcopy
from datetime import datetime
from math import isfinite

from src.scoring.cold_start import cold_start
from src.scoring.confidence import (
    JDT_EVIDENCE_SUPPORT_TYPE,
    confidence,
    jdt_evidence_support,
)
from src.scoring.config import (
    CONFIDENCE_LOW,
    CONFIDENCE_RECOMMENDED,
    HYBRID_WEIGHTS,
    RECENCY_HALF_LIFE_DAYS,
    WEIGHTS,
)
from src.scoring.recency import activity_category, recency
from src.scoring.workload import workload_category, workload_factor


def final_rank(candidates: list[dict], bug: dict, similar_bugs: list[dict],
               workload: dict[str, int | None], top_k: int = 5,
               now: datetime | None = None) -> list[dict]:
    """Return an explainable Top-K with the shared scoring output contract."""
    semantic_mode = any(
        "semantic_profile_available" in candidate.get("feature_evidence", {})
        for candidate in candidates
    )
    ranked = []
    for candidate in candidates:
        developer = str(candidate["developer_id"])
        original = candidate.get("feature_evidence", {})
        evidence = {key: (float(value) if _number(value) else value)
                    for key, value in original.items()}
        relevance = float(candidate.get("relevance_score", 0.0))
        similar_for_dev = [item for item in similar_bugs
                           if str(item.get("assignee") or "") == developer]
        similar_score = max((float(item.get("similarity", 0.0)) for item in similar_for_dev), default=0.0)
        raw_days = evidence.get("days_since_last", 9999.0)
        if raw_days < 9999:
            half_life = float(evidence.get("recency_half_life_days", RECENCY_HALF_LIFE_DAYS)
                              or RECENCY_HALF_LIFE_DAYS)
            recency_score = math.pow(0.5, max(0.0, raw_days) / max(half_life, 1e-9))
            recency_missing = False
            days = raw_days
        else:
            recency_score, recency_missing, days = recency(None, now)
        open_count = workload.get(developer)
        load_score, load_status = workload_factor(open_count)
        component_count = int(evidence.get("component_resolved_count", 0))
        temporal_component_count = float(evidence.get("temporal_component_resolved_count", component_count))
        product_count = int(evidence.get("product_resolved_count", 0))
        resolved_count = int(evidence.get("total_resolved", component_count))
        temporal_total = float(evidence.get("temporal_total_resolved", resolved_count))
        commit_count = int(evidence.get("commit_history_count", 0))
        ownership_match = bool(evidence.get("code_ownership_match", 0))
        code_owners = ({f"{str(bug.get('product') or '').casefold()}\u241f"
                        f"{str(bug.get('component') or '').casefold()}": [developer]}
                       if ownership_match else {})
        tfidf_sim = float(evidence.get("tfidf_sim", 0.0))
        if semantic_mode:
            # Expertise is computed only from resolution history or independent
            # cold-start evidence; neither semantic nor TF-IDF similarity is
            # reused here, avoiding double-counting the semantic signal.
            cold = cold_start(
                resolved_count, bug.get("product"), bug.get("component"),
                commit_history={"count": commit_count} if commit_count else None,
                code_owners=code_owners,
                component_resolved_count=component_count,
                tfidf_sim=0.0,
                similar_bug_max_sim=0.0,
            )
            temporal_product_count = float(evidence.get("temporal_product_resolved_count", product_count))
            if component_count > 0 or product_count > 0:
                expertise = (
                    0.70 * min(1.0, temporal_component_count / 5.0)
                    + 0.30 * min(1.0, temporal_product_count / 10.0)
                )
            elif cold["expertise_score"] is not None:
                expertise = float(cold["expertise_score"])
            else:
                expertise = 0.0
        else:
            cold = cold_start(resolved_count, bug.get("product"), bug.get("component"),
                              commit_history={"count": commit_count} if commit_count else None,
                              code_owners=code_owners,
                              component_resolved_count=component_count,
                              tfidf_sim=tfidf_sim,
                              similar_bug_max_sim=similar_score)
            if cold["expertise_score"] is not None:
                expertise = cold["expertise_score"]
            else:
                if temporal_component_count > 0:
                    component_norm = min(1.0, temporal_component_count / 5.0)
                    expertise = 0.65 * relevance + 0.35 * component_norm
                else:
                    expertise = relevance
        semantic_score = float(evidence.get("semantic_similarity", 0.0) or 0.0)
        components = {"expertise": float(expertise),
                      "similar_bug": float(semantic_score if semantic_mode else similar_score),
                      "recency": float(recency_score), "workload": float(load_score),
                      "ml": float(relevance)}
        if semantic_mode:
            score = (
                HYBRID_WEIGHTS["semantic_similarity"] * semantic_score
                + HYBRID_WEIGHTS["expertise"] * expertise
                + HYBRID_WEIGHTS["recency"] * recency_score
                + HYBRID_WEIGHTS["workload"] * load_score
            )
        else:
            score = sum(WEIGHTS[key] * components[key] for key in WEIGHTS)
        evidence.update({
            "days_since_last_activity": float(days if days is not None else 9999.0),
            "open_bug_count": float(open_count) if open_count is not None else None,
            "workload_status": load_status,
            "workload_tier": workload_category(open_count),
            "workload_factor": float(load_score),
            "recency_missing": float(recency_missing),
            "activity_tier": activity_category(days),
            "recency_source_days": float(days) if days is not None else 9999.0,
            "similar_bug_max_sim": max(float(evidence.get("similar_bug_max_sim", 0)), similar_score),
            "cold_start_flag": float(cold["cold_start_flag"]),
            "fallbacks_used": cold["fallbacks_used"],
            "expertise_final": float(expertise),
            "temporal_component_resolved_count": float(temporal_component_count),
            "temporal_total_resolved": float(temporal_total),
        })
        confidence_relevance = semantic_score if semantic_mode else relevance
        evidence_conf, insufficient, status = confidence(confidence_relevance, evidence)
        if cold["manual_review"] or insufficient:
            status = "manual_review"
        ranked.append({"developer_id": developer, "final_score": float(score),
                       "confidence": float(evidence_conf),
                       "evidence_confidence": float(evidence_conf), "status": status,
                       "components": components, "feature_evidence": evidence,
                       "insufficient_evidence": bool(insufficient),
                       "cold_start": bool(cold["cold_start_flag"])})
    ranked.sort(key=lambda item: (-item["final_score"], -item["confidence"], item["developer_id"]))
    # Final scores are weighted normalized signals in [0, 1]. The same
    # uncalibrated top-vs-second margin is attached to every candidate; it does
    # not reorder the ranked list and is not a probability.
    margin = (min(1.0, max(0.0, ranked[0]["final_score"] - ranked[1]["final_score"]))
              if len(ranked) > 1 else 0.0)
    for item in ranked:
        item["confidence"] = float(margin)
        item["confidence_type"] = "normalized top-1 minus top-2 score margin; uncalibrated, not probability"
    return ranked[:max(0, int(top_k))]


JDT_ROSTER_SIZE = 79
JDT_MARGIN_SCORE_TYPE = "uncalibrated Phase 4 LinearSVC decision margin"
JDT_RANK_UTILITY_TYPE = "ordinal rank utility; not probability or model confidence"


def final_rank_jdt(candidates: list[dict], top_k: int = 5) -> list[dict]:
    """Adapt the complete Member 2 JDT ranking to Member 3's output contract.

    All 79 sequentially ranked Member 2 candidates are required. The ordinal
    utility ``1 - (rank - 1) / 78`` is derived from Member 2 rank only. The
    expertise, recency, and similar-bug values are diagnostic components; no
    additional weights are applied because Member 2's model already uses
    those signals. Workload is explicitly unknown. Confidence is calculated
    only by :func:`jdt_evidence_support`, never from the LinearSVC margin.
    Candidates retain their original Member 2 order; confidence and workload
    do not reorder them. Scoring is applied to all candidates before Top-K.
    """
    if not isinstance(candidates, list) or len(candidates) != JDT_ROSTER_SIZE:
        raise ValueError(f"JDT scoring requires all {JDT_ROSTER_SIZE} Member 2 candidates.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= JDT_ROSTER_SIZE:
        raise ValueError(f"top_k must be an integer from 1 through {JDT_ROSTER_SIZE}.")

    seen: set[str] = set()
    ranked: list[dict] = []
    for expected_rank, candidate in enumerate(candidates, start=1):
        if not isinstance(candidate, dict):
            raise ValueError("Each Member 2 JDT candidate must be a dictionary.")
        developer_id = candidate.get("developer_id")
        if not isinstance(developer_id, str) or not developer_id.strip():
            raise ValueError("Each Member 2 JDT candidate requires a developer_id.")
        if developer_id in seen:
            raise ValueError("Member 2 JDT candidates contain a duplicate developer_id.")
        seen.add(developer_id)

        rank = candidate.get("rank")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank != expected_rank:
            raise ValueError("Candidates must retain Member 2's complete sequential rank order.")
        margin = candidate.get("ml_score")
        if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not isfinite(float(margin)):
            raise ValueError("ml_score must be a finite LinearSVC decision margin.")
        if candidate.get("ml_score_type") != JDT_MARGIN_SCORE_TYPE:
            raise ValueError("ml_score_type must identify the uncalibrated LinearSVC margin.")

        raw_evidence = candidate.get("evidence", {})
        if raw_evidence is None:
            raw_evidence = {}
        if not isinstance(raw_evidence, dict):
            raise ValueError("Member 2 evidence must be a dictionary when supplied.")
        history_count = _jdt_nonnegative_count(
            raw_evidence, "historical_verified_bug_count"
        )
        component_count = _jdt_nonnegative_count(
            raw_evidence, "verified_component_assignment_count"
        )
        if component_count > history_count:
            raise ValueError("Component assignment count cannot exceed verified history count.")

        utility = 1.0 - (rank - 1) / (JDT_ROSTER_SIZE - 1)
        evidence_support = jdt_evidence_support(raw_evidence)
        if history_count == 0:
            history_status = "cold_start"
            status = "manual_review"
        elif component_count == 0:
            history_status = "no_component_history"
            status = "manual_review"
        else:
            history_status = "has_component_history"
            if evidence_support >= CONFIDENCE_RECOMMENDED:
                status = "recommended"
            elif evidence_support >= CONFIDENCE_LOW:
                status = "low_confidence"
            else:
                status = "manual_review"

        member2_evidence = deepcopy(raw_evidence)
        feature_evidence = deepcopy(raw_evidence)
        feature_evidence["workload_status"] = "unknown"
        components = {
            "rank_utility": utility,
            "expertise": _jdt_diagnostic(candidate, "expertise_score"),
            "recency": _jdt_diagnostic(candidate, "recency_score"),
            "similar_bug": _jdt_diagnostic(candidate, "similar_bug_experience_score"),
            "workload": None,
        }

        scored = deepcopy(candidate)
        scored.update(
            {
                "developer_id": developer_id,
                "rank": rank,
                "final_score": utility,
                "final_score_type": JDT_RANK_UTILITY_TYPE,
                "rank_utility": utility,
                "rank_utility_type": JDT_RANK_UTILITY_TYPE,
                "confidence": evidence_support,
                "confidence_type": JDT_EVIDENCE_SUPPORT_TYPE,
                "status": status,
                "candidate_history_status": history_status,
                "components": components,
                "feature_evidence": feature_evidence,
                "member2_evidence": member2_evidence,
                "workload_status": "unknown",
                "insufficient_evidence": evidence_support == 0.0,
            }
        )
        ranked.append(scored)

    # Do not sort: input order is Member 2's established ranking.
    return ranked[:top_k]


def _jdt_nonnegative_count(evidence: dict, field: str) -> int:
    value = evidence.get(field)
    if value is None:
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite nonnegative integer.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a finite nonnegative integer.") from error
    if not isfinite(numeric) or numeric < 0 or not numeric.is_integer():
        raise ValueError(f"{field} must be a finite nonnegative integer.")
    return int(numeric)


def _jdt_diagnostic(candidate: dict, field: str) -> float | None:
    value = candidate.get(field)
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite score between zero and one.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a finite score between zero and one.") from error
    if not isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        raise ValueError(f"{field} must be a finite score between zero and one.")
    return numeric


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)
