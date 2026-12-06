# Member 2: Final Contribution

## Problem addressed

Member 2 provides a leakage-aware ML ranking of developers for a new JDT bug,
uses verified historical assignments for expertise and recency evidence,
explains each recommendation from computed facts, and exposes a structured
interface for Member 3's scoring engine and Member 4's backend.

## Work completed by phase

| Phase | Contribution |
|---|---|
| 1 — Inspection | Inspected the original JDT datasets, labels, timestamp and developer-ID fields, missingness, duplicates, and trainable verified records. Original CSVs remain unchanged. |
| 2 — Preprocessing/baselines | Created a `known_entry`-only chronological split, training-only TF-IDF, and Logistic Regression, LinearSVC, and Random Forest baselines with class weighting. |
| 3 — Expertise/recency | Added candidate-level counts, component expertise, similar historical bug text, recent 30/90/365-day activity, and elapsed-time features with a strict prior-assignment cutoff. |
| 4 — Combined model | Tuned LinearSVC and Logistic Regression on an inner chronological training/validation split; evaluated once on the frozen outer holdout. |
| 5 — Recommendation | Added `recommend_developers`, a stable ranked output with raw model margin, relevance evidence, cold-start handling, and Member 3 integration boundary. |
| 6 — Explainability | Added structured evidence explanations and exact additive LinearSVC feature-group margin contributions with score/evidence consistency checks. |
| 7 — Final evaluation | Reconstructed Phase 2/4 rankings, invoked the Phase 5 API on all 331 holdout bugs, validated exact rank parity, and wrote new comparison, error-analysis, performance, and report artifacts. |
| 8 — Integration/docs | Documented Member 3/4 contracts, added a marked request fixture and redacted real-data demo, updated the ML README, and wrote this contribution summary. |

## Algorithms and techniques

- Title and description unigram/bigram TF-IDF fitted only on the applicable
  chronological training partition.
- Balanced class weights to address candidate-pair imbalance; no SMOTE or
  synthetic oversampling.
- Phase 2 text-only Logistic Regression, Linear SVM, and Random Forest
  baselines.
- Phase 4 candidate-pair combined LinearSVC and Logistic Regression using
  bug text, bug metadata, and prior verified expertise/recency.
- Strict historical event eligibility:
  `assignment_time < prediction_timestamp`.
- Phase 6 exact linear decomposition `feature_value * coefficient`, grouped
  into title TF-IDF, description TF-IDF, bug metadata, and developer
  expertise/recency. Group sums plus intercept reconstruct the raw margin.
- No SHAP/LIME package, because the saved binary LinearSVC supports exact
  additive contributions directly.
- Model rank comes from the uncalibrated LinearSVC margin; evidence scores
  are returned separately and are not combined into a duplicate Member 3
  score.
- SBERT exists elsewhere in `src/ml/sbert_experiments.py` and
  `src/bugsim/sbert_similarity.py` as a separate experiment. It is not the
  selected Member 2 Phase 4/5 model.

## Data and final model results

The source dataset contains 33,246 rows: 1,651 verified `known_entry`
assignments and 31,595 provisional assignments. The supervised split uses
1,298 training bugs and 331 holdout bugs; 22 earlier-created records are
excluded because their assignment events were unavailable at the cutoff.
Provisional records are not supervised targets or history features.

The frozen test set has 143 seen-developer targets and 188 unseen-developer
targets. Overall results across all 331 bugs are reported first; unseen
targets remain misses in this denominator:

| Model | Top-1 | Top-3 | Top-5 | MRR |
|---|---:|---:|---:|---:|
| Phase 2 text-only Linear SVM | 0.0363 | 0.0846 | 0.1269 | 0.0838 |
| Phase 4 combined LinearSVC | 0.1178 | 0.1994 | 0.2175 | 0.1841 |
| Phase 5 recommendation API | 0.1178 | 0.1994 | 0.2175 | 0.1841 |

The default candidate roster contains 79 developers. Phase 4 and Phase 5
share the same trained ranker; the equality is expected, and Phase 5 is not a
new model-performance gain. The Phase 5 API's full ranking matched Phase 4
for all 331 bugs.

| Model | Cohort | Bugs | Top-1 | Top-3 | Top-5 | MRR |
|---|---|---:|---:|---:|---:|---:|
| Phase 2 text-only LinearSVC | Seen targets | 143 | 0.0839 | 0.1958 | 0.2937 | 0.1939 |
| Phase 4 combined LinearSVC | Seen targets | 143 | 0.2727 | 0.4615 | 0.5035 | 0.4261 |
| Phase 5 recommendation API | Seen targets | 143 | 0.2727 | 0.4615 | 0.5035 | 0.4261 |
| Phase 2 text-only LinearSVC | Unseen targets | 188 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Phase 4 combined LinearSVC | Unseen targets | 188 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Phase 5 recommendation API | Unseen targets | 188 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

All 188 unseen targets are outside the fixed candidate roster, so the model
cannot return their actual assigned developers. Those misses are retained in
the overall metrics; the seen-target cohort alone must not be presented as
overall performance.

Full results, precision/recall, cohorts, error categories, and local latency
are in `docs/member2_phase7_final_evaluation.md` and the `jdt_phase7_*` files
under `data/processed/`. The public API ranking exactly matched the Phase 4
ranking on all 331 test bugs. The stored Phase 7 run records a full-roster API
median of 0.634153 seconds/query and P95 of 0.764123 seconds/query over 331
sequential calls. These local timings are not a production SLA.

## Files created in Phases 6–8

- `ml_model/explainability.py`
- `ml_model/evaluate_member2_final.py`
- `ml_model/demo_member2_integration.py`
- `tests/ml/test_explainability.py`
- `tests/fixtures/member2_bug_report.json` — marked unit-test-only fixture.
- `docs/member2_phase7_final_evaluation.md`
- `docs/member2_phase8_integration.md`
- `docs/member2_final_contribution.md`
- `data/processed/jdt_phase7_final_model_comparison.csv`
- `data/processed/jdt_phase7_error_analysis.csv`
- `data/processed/jdt_phase7_performance.json`

## Files modified in Phases 6–8

- `ml_model/developer_recommender.py` — exposes structured explanations and
  exact model contribution details while preserving Phase 5 ranking order.
- `tests/ml/test_developer_recommender.py` — reads the marked request fixture.
- `ml_model/README.md` — documents the current verified JDT workflow and
  integrations.

Existing Phase 2–5 scripts, tests, reports, and model artifacts were inspected
and reused; they were not retrained or overwritten during Phase 6–8.

## Testing

On 2026-11-28, the scoped Phase 9 regression command completed with **107
passed and one pytest configuration warning**. It included all 55 tests under
`tests/ml`, JDT registry/adapter/scoring/API tests, and selected legacy
API/scoring tests. It was not the entire project suite. A previous full
pytest collection reported **10 errors** in unrelated server-dependent
frontend/backend checks requiring running services on ports 8002, 8003, 5173,
and 5174. No browser end-to-end test was performed.

## Individual contribution and limitations

Member 2 owns the dataset-specific ML preprocessing, candidate feature
engineering, baseline and combined models, ranking interface, explanation
payload, and isolated evaluation/docs. Member 2 does not own the original
source data, Member 3's final score, or Member 4's backend/frontend.

The experiment uses one chronological holdout with 331 bugs and a closed
79-developer roster. The 188 unseen-target rows are unavoidable misses under
that roster. Cold-start targets cannot be recommended without a
separately vetted roster/source and suitable training evidence. The dataset
does not provide reliable resolution times or historical text snapshots.
Linear margins are uncalibrated. Additional temporal cutoffs, probability
calibration if needed, backend identity authorization, workload integration,
and concurrent load testing remain future/team integration work.


These results support a research/demo prototype, not a production-readiness
claim. Member 2's LinearSVC decision values are uncalibrated margins, not
probabilities. Exact additive margin contributions are implemented; SHAP and
LIME are not used.
