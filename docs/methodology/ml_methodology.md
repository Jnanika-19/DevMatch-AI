# Machine Learning Methodology

This document separates the current Member 2 JDT experiment from the legacy
`src/ml` application pipeline. The measured JDT results below refer only to
the former. Details of the latter are retained at the end as historical
implementation notes, not current Member 2 results.

## Current Member 2 JDT pipeline

### Dataset and preparation

The primary source is `data/raw/jdt_training_primary.csv`, with 33,246 rows:
1,651 verified `known_entry` records and 31,595 `provisional` records.
Provisional assignments are exploratory and are excluded from supervised
targets and candidate history. The profile and component-expertise tables
are validated for reconciliation but their full-dataset aggregates are not
used as predictive features. See `ml_model/jdt_dataset.py` and
`data/processed/jdt_preprocessing_report.json`.

The split is chronological by bug creation time, with a second availability
condition on the assignment label. Training has 1,298 bugs and the holdout
has 331; 22 pre-cutoff bugs are excluded because their assignment events
occurred at or after the cutoff. The cutoff is recorded in the preprocessing
report. Training labels must be available strictly before it; test creation
times are at or after it.

### Phases 2–5

- **Phase 2:** title/description unigram/bigram TF-IDF fitted on training
  text, followed by Logistic Regression, LinearSVC, and Random Forest
  baselines. The text-only LinearSVC is the Phase 2 comparator.
- **Phase 3:** features are built from verified assignments with
  `assignment_time < prediction_timestamp`. They include component history,
  expertise share, recency and recent activity windows, and TF-IDF cosine
  similarity to historical bug text.
- **Phase 4:** a binary candidate-pair model uses separate title and
  description TF-IDF, one-hot product/component/severity/priority, and
  numeric Phase 3 evidence. The selected model is a combined LinearSVC;
  Logistic Regression is also compared. Tuning uses an inner chronological
  split of training data and MRR, with balanced class weights. Candidate and
  target IDs are identifiers/labels, not predictive features.
- **Phase 5:** `ml_model.developer_recommender.recommend_developers` loads and
  uses the saved Phase 4 LinearSVC and fitted transforms. By default it ranks
  the 79 developers in the training roster. It returns raw decision margins
  and separate evidence scores.

Evaluation is on 331 chronological holdout bugs: 143 targets are in the
training roster and 188 are not. Overall metrics retain all 331 bugs. The
closed 79-developer roster cannot return the 188 unseen target IDs, so those
rows count as misses; their cohort metrics are zero by construction. Phase 4
and Phase 5 both achieved overall Top-1 11.78%, Top-3 19.94%, Top-5 21.75%,
and MRR 0.1841. Phase 5 matched Phase 4's full ranking for every one of the
331 bugs; it is the same model exposed through an API, not a separate model
gain. Full precision and cohort results are in
`docs/member2_phase7_final_evaluation.md` and
`data/processed/jdt_phase7_final_model_comparison.csv`.

### Score interpretation and explanations

LinearSVC `decision_function` values are uncalibrated ranking margins, not
probabilities or calibrated confidence. `ml_model.explainability` computes
sparse feature value times coefficient contributions for title TF-IDF,
description TF-IDF, bug metadata, and developer expertise/recency. Their sum
plus the intercept reconstructs the model margin, with a numeric consistency
check. This exact linear decomposition uses neither SHAP nor LIME and is not
a causal explanation.

Expertise is `component_count / (component_count + 2)`; component relevance
is prior component assignments divided by all prior verified assignments;
recency is `exp(-days_since_last_component / 365)`; similar-bug experience is
the capped similarity sum scaled by the square root of prior verified bug
count. The builder excludes equal-time and future assignments. The dataset
does not provide a dependable resolution timestamp, and it lacks historical
title/description snapshots, so resolution-time features and proof of
historical text availability are unavailable.

SBERT code exists elsewhere under `src/ml/sbert_experiments.py` and
`src/bugsim/sbert_similarity.py` as a separate experiment. SBERT is not used
by the selected Member 2 Phase 4/5 model. No probability calibration is
implemented for that LinearSVC.

### Integrated JDT serving path

The React JDT form posts a public report to `POST /api/jdt/bugs`. FastAPI
validates the product, component, severity and priority and generates the
prediction timestamp on the server. The JDT adapter loads the verified
79-developer registry and calls `recommend_developers` with the saved Phase 4
artifact and verified JDT history. Member 3's `final_rank_jdt` receives the
complete ranking, computes ordinal rank utility for each candidate, and keeps
Member 2's order. It does not apply extra expertise, recency, or similarity
weights. The API persists the bug and selected recommendations to SQLite; the
React view renders the response and can display saved JDT bug details.

This path is separate from legacy `POST /api/bugs`, which uses
`src/app/pipeline.py` and the legacy `src/ml` recommender. JDT developer
profiles come from the verified JDT registry, not the SQLite legacy synthetic
developer directory. JDT workload is unknown and is not used for ranking.

Member 3's JDT `final_score` is `1 - (rank - 1) / 78`, labeled **ordinal rank
utility; not probability or model confidence**. The raw `ml_score` remains an
**uncalibrated Phase 4 LinearSVC decision margin**. Confidence is calculated
separately using only verified evidence:

```text
0.25 * (I(historical_verified_bug_count > 0)
      + I(verified_component_assignment_count > 0)
      + I(days_since_last_component is not null)
      + I(similar_bug_count > 0))
```

Its label is **heuristic evidence support; uncalibrated**, not probability.
Missing evidence fields contribute zero to their indicator. A candidate with
zero verified historical bugs is a true cold-start candidate; a candidate with
verified history but zero assignments in the submitted component is instead
marked as having no component history.

### Test status and limitations

The scoped Phase 9 regression command on 2026-11-28 completed with 107 passed
and one pytest configuration warning. It included all 55 tests under
`tests/ml`, plus the JDT registry, adapter, scoring, API, and selected legacy
API/scoring tests. This does not establish that the entire project suite
passes. A previous full pytest collection had 10 errors in unrelated live
service checks requiring services on ports 8002, 8003, 5173, and 5174. Browser
end-to-end testing was not performed.

This is one chronological holdout with a closed roster, limited verified
labels, substantial target imbalance, and 188 of 331 test targets outside
the candidate roster. Further temporal cutoffs and a separately vetted
candidate roster are needed to assess generalization. Operational readiness,
service concurrency, workload integration, and calibration are not
established by these model results.

## Legacy `src/ml` application pipeline (historical)

The earlier application implementation under `src/ml/` is distinct from the
current Member 2 experiment. Its generic `src/ml/model.py` uses pairwise
features and Random Forest or Logistic Regression, while
`src/ml/recommender.py` consumes a saved generic application bundle. Earlier
documentation described probability scores for that path. Those details,
its historical synthetic/application evaluation metrics, and claims about
training on an arbitrary supplied dataset do not describe the JDT
LinearSVC, its saved artifact, or its Phase 7 results. Retain them only as
legacy implementation context; do not combine their metrics with the Member
2 JDT results above.
