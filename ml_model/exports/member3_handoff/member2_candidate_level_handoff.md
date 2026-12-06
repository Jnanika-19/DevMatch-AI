# Member 2 candidate-level handoff for Member 3

## Contents

- `member2_candidate_scores_331x79.csv`: one row per chronological test bug;
  after `bug_id` and `prediction_timestamp_utc`, the 79 columns are raw
  Phase 4 combined LinearSVC decision margins for the candidate developers.
  The score block is exactly 331 by 79. These are uncalibrated ranking margins,
  not probabilities or assignment-policy scores.
- `member2_candidate_features_331x79.csv`: one row for each of the 331 x 79
  bug/candidate pairs. It contains the prediction timestamp, component, and
  the 18 numeric expertise, similarity, activity, and recency features. The
  candidate ID is a join key, not an input feature. Missing elapsed-day values
  are preserved as empty CSV cells and mean no prior eligible activity.
- `member2_ground_truth.csv`: the verified `known_entry` developer and
  assignment time for each test bug. This is evaluation-only; do not merge it
  into inference features or model inputs.
- `member2_candidate_roster.csv`: the exact sorted 79-developer Phase 4 pool.
- `member2_numeric_input_columns.json`: the exact numeric model input column
  names, plus descriptions of the TF-IDF and categorical metadata inputs and
  fields explicitly excluded from prediction.
- `member2_candidate_export_validation.json`: counts, leakage checks, model
  score reproduction checks, and artifact validation results.
- `export_member2_candidate_predictions.py`: reproducible export script. Run
  it from the Member 2 repository root after installing the project's
  requirements.

## Evaluation protocol and provenance

The export uses the saved Phase 4 `combined_linear_svm` artifact, saved
training-only TF-IDF vectorizer, the verified chronological `known_entry`
training/test split, and the same temporal candidate-feature builder used by
Phase 4. It does not fit, tune, or overwrite a model. Test labels are read
only for the separate ground-truth file and final integrity checks.

For each bug, developer evidence is computed from verified training
assignments strictly earlier than that bug's prediction timestamp. The TF-IDF
vocabulary and all model transformers are loaded from their saved training
fit. The candidate ID, ground-truth developer ID, bug ID, assignment-time
label, and test membership are not model input columns.

The exporter independently recomputes every candidate score. It checks all
saved Phase 4 top-five scores and rankings, then verifies its full 79-developer
ordering against the evaluator's independently reconstructed ranking before
creating the ZIP. Row ordering and candidate column ordering are deterministic.

## How Member 3 should use this handoff

Join the score matrix and feature table by `(bug_id, candidate_developer_id)`.
Join ground truth only when evaluating a policy on the held-out test set. Use
the candidate roster to distinguish targets outside the closed 79-developer
pool; the supplied test set contains both seen and unseen targets. Keep
Member 2's uncalibrated ML margin distinct from Member 3's workload/policy
score and report the ranking baseline separately.

This package contains test-set bug identifiers and verified assigned
developer identifiers for internal project evaluation. Handle it as project
data; do not publish it outside the approved team repository.
