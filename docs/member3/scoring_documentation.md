# Member 3 — Scoring Documentation

## Formula

`final_score = 0.40 × expertise + 0.20 × similar_bug + 0.20 × recency + 0.20 × workload_factor`

`expertise` is the ML relevance score for established developers. A developer with fewer than three resolved bugs is cold start; if no fallback exists, expertise is zero and the recommendation is manual review. `similar_bug` is the highest TF-IDF similarity among resolved neighbors assigned to the candidate. `recency = exp(-days / 180)` for known activity; this follows the specified 180-day exponential decay constant. Missing activity receives 0.1 and is flagged. `workload_factor = 1 / (1 + open_bug_count / 10)`; unknown workload receives neutral 0.8 and remains explicitly unknown.

## Worked example

Suppose expertise = 0.80, similar_bug = 0.50, last component activity was 180 days ago, and the developer has 10 open bugs. Then recency = `exp(-180/180) = 0.3679`, workload = `1/(1+10/10) = 0.5`, and final score = `0.40(0.80)+0.20(0.50)+0.20(0.3679)+0.20(0.50) = 0.5936`.

Confidence is `min(1, evidence_count/5) × relevance_score` when no calibration set exists. Confidence ≥0.6 is recommended; 0.3–0.6 is low confidence; below 0.3 or no nonzero evidence is manual review. This is a heuristic, not a calibrated probability.

## Cold start

For fewer than three resolved bugs, fallbacks are tried in order: commit history, code-owner mapping, then a matching component profile. Every selected fallback is written into `feature_evidence.fallbacks_used`. With no fallback evidence the candidate is flagged for manual review.

## Experimental SBERT hybrid

When a model profile bundle contains semantic developer profiles, the ranker uses the configurable starting formula:

`final_score = 0.50 × semantic_similarity + 0.25 × developer_expertise + 0.15 × recency + 0.10 × workload_factor`

These weights are experimental starting values, not tuned or claimed to be optimal. They are defined in `src/scoring/config.py` as `HYBRID_WEIGHTS`.

Semantic profiles are unit-normalized means of embeddings for a developer's resolved, assigned bugs. A profile is enabled after at least two historical resolutions (`SEMANTIC_MIN_HISTORY`). Query similarity is the cosine between the submitted bug embedding and that developer centroid. Temporal profile construction uses only resolutions strictly before the supplied `as_of` timestamp.

Hybrid developer expertise uses the existing recency-weighted component and product resolution counts, with independent cold-start evidence only when relevant history is absent. Semantic similarity and TF-IDF similarity are excluded from that expertise calculation, so the same text signal is not scored twice. Existing recency and workload calculations remain unchanged. Developers without enough semantic history receive no fabricated semantic value; their semantic score is zero, profile availability is false, and the usual confidence/manual-review rules apply.

The TF-IDF feature generation and trained LinearSVC/pairwise baseline are unchanged. New model artifacts include semantic profiles after training; older artifacts without them continue to use the legacy scoring formula until rebuilt.
