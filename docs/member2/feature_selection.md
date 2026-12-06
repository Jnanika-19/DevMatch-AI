# Adaptive Feature Selection

Scores combine normalized mutual information and Random Forest importance. A feature-score quantile is selected by GroupKFold CV over bug IDs; the quantile adapts to the examples-to-features ratio.

Selected quantile: `0.390`; CV F1: `0.1682418358774834`.

## Adaptive features

- `tfidf_sim` — 1.0000
- `component_resolved_count` — 0.7189
- `product_resolved_count` — 0.4501
- `similar_bug_max_sim` — 0.4333
- `severity_encoded` — 0.3592
- `days_since_last` — 0.9550

## Fixed top-five baseline

- `tfidf_sim` — 1.0000
- `days_since_last` — 0.9550
- `component_resolved_count` — 0.7189
- `product_resolved_count` — 0.4501
- `similar_bug_max_sim` — 0.4333

Metrics in this report are selected using training-only folds; final comparisons are in `model_comparison.md`.
