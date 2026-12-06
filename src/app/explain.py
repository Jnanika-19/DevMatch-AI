"""Turn measured numeric candidate evidence into short, auditable explanations."""

from __future__ import annotations


def explanations(feature_evidence: dict, workload_median: float | None = None) -> list[dict]:
    evidence = feature_evidence
    output = []
    if float(evidence.get("semantic_profile_available", 0) or 0) > 0:
        similarity = float(evidence.get("semantic_similarity", 0) or 0)
        history_count = float(evidence.get("semantic_profile_count", 0) or 0)
        output.append({
            "text": f"Semantic similarity to resolved developer history: {similarity:.2f} ({int(history_count)} bugs)",
            "feature": "semantic_similarity", "value": similarity,
        })
    component_count = float(evidence.get("component_resolved_count", 0) or 0)
    if component_count > 0:
        output.append({"text": f"Has resolved {int(component_count)} bugs in this component",
                       "feature": "component_resolved_count", "value": component_count})
    temporal_count = float(evidence.get("temporal_component_resolved_count", 0) or 0)
    if temporal_count > 0 and temporal_count != component_count:
        output.append({"text": f"Recency-weighted component expertise: {temporal_count:.2f}",
                       "feature": "temporal_component_resolved_count", "value": temporal_count})
    similar_hits = float(evidence.get("similar_bug_hits", 0) or 0)
    if similar_hits > 0:
        output.append({"text": f"Previously resolved {int(similar_hits)} similar bugs",
                       "feature": "similar_bug_hits", "value": similar_hits})
    days = float(evidence.get("days_since_last_activity", 9999) or 9999)
    if days <= 90:
        output.append({"text": f"Recent activity: last active {int(days)} days ago",
                       "feature": "days_since_last_activity", "value": days})
    elif days > 365 and days < 9999:
        output.append({"text": f"Inactivity notice: last active {int(days)} days ago",
                       "feature": "days_since_last_activity", "value": days})
    count = evidence.get("open_bug_count")
    if count is not None:
        if workload_median is not None and float(count) < workload_median:
            output.append({"text": f"Lower current workload than median ({int(count)} open bugs)",
                           "feature": "open_bug_count", "value": float(count)})
        elif float(count) > 10:
            output.append({"text": f"Heavy workload penalty applied ({int(count)} open bugs)",
                           "feature": "open_bug_count", "value": float(count)})
    if float(evidence.get("cold_start_flag", 0) or 0) > 0:
        fallbacks = evidence.get("fallbacks_used", [])
        fb_str = f" via {', '.join(fallbacks)}" if fallbacks else ""
        output.append({"text": f"Limited resolution history; recommendation uses fallback signals{fb_str}",
                       "feature": "cold_start_flag", "value": float(evidence["cold_start_flag"])})
    tfidf = float(evidence.get("tfidf_sim", 0) or 0)
    if tfidf > 0:
        output.append({"text": f"Bug text aligns with developer expertise (similarity {tfidf:.2f})",
                       "feature": "tfidf_sim", "value": tfidf})
    return output


def synthesize_explanation(candidate: dict, bug: dict | None = None) -> str:
    """Construct a coherent natural-language explanation synthesized from actual computed features."""
    evidence = candidate.get("feature_evidence", {})
    components = candidate.get("components", {})
    cold_flag = float(evidence.get("cold_start_flag", 0) or 0) > 0
    fallbacks = evidence.get("fallbacks_used", [])
    comp_name = str(bug.get("component") if bug else "").strip()
    component_label = f"in component '{comp_name}'" if comp_name else "in the reported component"

    clauses = []

    if float(evidence.get("semantic_profile_available", 0) or 0) > 0:
        similarity = float(evidence.get("semantic_similarity", 0) or 0)
        history_count = int(float(evidence.get("semantic_profile_count", 0) or 0))
        clauses.append(
            f"semantic similarity {similarity:.2f} against {history_count} resolved historical bugs"
        )

    # 1. Expertise & Fallback clause
    if cold_flag:
        if "description_similarity" in fallbacks:
            sim_val = float(evidence.get("tfidf_sim", 0) or 0)
            clauses.append(f"cold-start fallback with bug description similarity ({sim_val:.2f}) and technical text alignment")
        elif "commit_history" in fallbacks:
            clauses.append("cold-start fallback via repository commit activity")
        elif "code_ownership" in fallbacks:
            clauses.append(f"code ownership designation {component_label}")
        elif "component_profile" in fallbacks:
            clauses.append(f"initial historical activity {component_label}")
        else:
            clauses.append("limited historical records (manual review suggested)")
    else:
        c_count = int(evidence.get("component_resolved_count", 0) or 0)
        t_count = float(evidence.get("temporal_component_resolved_count", c_count) or 0)
        total_res = int(evidence.get("total_resolved", 0) or 0)
        if c_count >= 5:
            clauses.append(f"strong expertise {component_label} ({c_count} resolved bugs, recency-weighted: {t_count:.1f})")
        elif c_count > 0:
            clauses.append(f"relevant historical bug-fixing experience {component_label} ({c_count} resolved)")
        elif total_res > 0:
            clauses.append(f"general domain proficiency ({total_res} total resolved bugs)")

    # 2. Similar bug / text similarity clause
    similar_hits = int(evidence.get("similar_bug_hits", 0) or 0)
    sim_max = float(evidence.get("similar_bug_max_sim", 0) or 0)
    if similar_hits > 0:
        clauses.append(f"previously resolved {similar_hits} similar bug(s) (similarity {sim_max:.2f})")
    elif not cold_flag:
        tfidf = float(evidence.get("tfidf_sim", 0) or 0)
        if tfidf >= 0.20:
            clauses.append(f"high text similarity with historical resolutions ({tfidf:.2f})")

    # 3. Recency clause
    days = evidence.get("days_since_last_activity")
    if days is not None and float(days) < 9999:
        d = int(float(days))
        if d <= 30:
            clauses.append(f"very recent contributions ({d} days ago)")
        elif d <= 90:
            clauses.append(f"recent contributions ({d} days ago)")
        elif d <= 180:
            clauses.append(f"active within 6 months ({d} days ago)")
        elif d > 365:
            clauses.append(f"outdated recent activity ({d} days ago)")
    elif evidence.get("recency_missing"):
        clauses.append("no recent activity on record")

    # 4. Workload clause
    open_count = evidence.get("open_bug_count")
    workload_status = evidence.get("workload_status", "unknown")
    if open_count is None or workload_status == "unknown":
        clauses.append("manageable neutral workload (open count unrecorded)")
    else:
        cnt = int(float(open_count))
        if cnt == 0:
            clauses.append("optimal availability (0 open bugs)")
        elif cnt <= 5:
            clauses.append(f"manageable workload ({cnt} open bugs)")
        elif cnt <= 10:
            clauses.append(f"moderate workload ({cnt} open bugs)")
        else:
            clauses.append(f"heavy current workload ({cnt} open bugs, penalty applied)")

    if not clauses:
        return "This developer is recommended based on overall model relevance and candidate baseline scoring."

    if len(clauses) == 1:
        return f"This developer is recommended because of {clauses[0]}."

    return "This developer is recommended because of " + ", ".join(clauses[:-1]) + f", with {clauses[-1]}."
