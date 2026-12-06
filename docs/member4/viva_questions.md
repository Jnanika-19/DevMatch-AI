# BugWise Viva Questions and Answers

These answers describe the current integrated JDT workflow first. The legacy
application route is documented separately at the end because it uses a
different recommender and developer directory.

## Current JDT pipeline

1. **What problem does BugWise address?**  
   It ranks developers with verified JDT assignment history who may be
   relevant to a new JDT bug. The result supports human triage; it does not
   automatically assign a bug.

2. **What data does the Member 2 JDT model use?**  
   The primary JDT source has 33,246 rows: 1,651 verified `known_entry`
   records and 31,595 provisional records. Supervised training and verified
   history use the `known_entry` records; provisional records are excluded.

3. **How was the training/test split made?**  
   The split is chronological and also checks when assignment labels became
   available. It has 1,298 training bugs and 331 test bugs; 22 earlier records
   were excluded because their assignment labels were not available by the
   cutoff. Feature history only uses assignments strictly earlier than a
   prediction timestamp.

4. **How is report text represented?**  
   Title and description are transformed with unigram/bigram TF-IDF. The
   vectorizers are fitted on training text and reused for inference.

5. **Which models were compared and which was selected?**  
   Phase 2 compared Logistic Regression, LinearSVC and Random Forest on text.
   The selected Phase 4 model is a combined candidate-pair LinearSVC using
   title and description TF-IDF, bug metadata, and temporal developer
   evidence. The saved artifact is used for serving; the API does not retrain.

6. **What does the model score mean?**  
   `ml_score` is an uncalibrated LinearSVC decision margin. The model uses
   margins to order the 79 known candidates. A margin is not a probability;
   it can be negative and must not be presented as a percentage.

7. **What does Member 3 add?**  
   `final_rank_jdt` requires all 79 candidates and computes
   `1 - (rank - 1) / 78`, labeled ordinal rank utility. It preserves Member 2's
   order and does not apply new expertise, recency, similarity or workload
   weights because the Member 2 model already incorporates its historical
   features.

8. **How is the model explained?**  
   The LinearSVC is linear, so each input feature's value times its learned
   coefficient can be grouped into title TF-IDF, description TF-IDF, bug
   metadata, and developer expertise/recency contributions. Those group sums
   plus the intercept reconstruct the raw decision margin. This is an exact
   additive model decomposition, not a causal explanation. SHAP and LIME are
   not used.

9. **How are expertise and recency represented?**  
   The verified history contributes component assignment counts, component
   expertise, elapsed time since component activity, activity windows, and
   historical bug-text similarity. Only assignment events strictly before
   the prediction timestamp are eligible. JDT public submission timestamps
   are generated on the server.

10. **What does the displayed confidence mean?**  
    It is the deterministic, uncalibrated evidence-support heuristic
    `0.25 * (I(history_count > 0) + I(component_count > 0) +
    I(days_since_last_component is not null) + I(similar_bug_count > 0))`.
    A missing field contributes zero. This indicates how many specified
    evidence types are present; it is not a calibrated chance of a correct
    recommendation and it does not reorder candidates.

11. **How are cold-start candidates distinguished?**  
    A developer with zero verified historical assignments is a true
    cold-start candidate. A developer with some verified history but zero
    assignments in the submitted component is a known developer with no
    history in that component. These states are reported separately.

12. **What is the limitation of the 79-person roster?**  
    The holdout contains 143 targets in the roster and 188 target developers
    outside it. The fixed roster cannot recommend those 188 target IDs, so
    they count as misses in the overall metrics. A broader roster requires
    independently verified identities and suitable history; no mapping is
    inferred from the legacy synthetic directory.

13. **What are the final holdout results?**  
    Across all 331 chronological test bugs, Phase 4 and Phase 5 both achieved
    Top-1 11.78%, Top-3 19.94%, Top-5 21.75%, and MRR 0.1841. Overall results
    are reported before seen-target results and retain unseen targets in the
    denominator.

14. **Why are Phase 4 and Phase 5 metrics identical?**  
    Phase 5 exposes the same saved Phase 4 ranking through the recommender
    API. The API reproduced the full Phase 4 ranking on all 331 holdout bugs;
    it did not add a second trained model or improve the model metrics.

15. **How does the application connect the components?**  
    The React JDT form sends a report to FastAPI `POST /api/jdt/bugs`. The
    request is validated, Member 2 ranks the verified JDT roster, Member 3
    preserves the ranking and adds ordinal utility/evidence support, and the
    API stores the bug and recommendations in SQLite. The frontend renders
    the response and can retrieve saved JDT bug details.

16. **Where does the JDT developer directory come from?**  
    `GET /api/jdt/developers` and the developer detail route read the verified
    JDT registry and training history. JDT IDs do not require rows in the
    legacy SQLite developers table.

17. **Why is workload shown as unknown?**  
    There is no verified JDT workload source in this integration. The system
    does not copy synthetic application workload into a JDT recommendation;
    workload remains null/unknown and does not affect its rank.

18. **How are recommendations and explanations saved?**  
    The API uses the existing SQLite bug and recommendation tables. Each JDT
    recommendation stores its provenance, score-type labels, Member 2
    evidence, model contribution, explanation, history status, and unknown
    workload in the existing explanation JSON field. It does not need a
    synthetic developer foreign-key row.

19. **Was the full test suite and browser flow verified?**  
    The scoped Phase 9 regression command passed 107 selected tests, including
    the 55 ML tests, with one pytest configuration warning. It did not run
    the full suite. A previous full collection had 10 service-dependent
    errors, and browser end-to-end testing was not performed.

20. **Is BugWise production-ready?**  
    No production-readiness claim is established. The JDT evidence is one
    chronological holdout, 188 of 331 targets are outside the roster,
    margins and evidence support are uncalibrated, historical text snapshots
    and reliable resolution times are unavailable, workload is unknown, and
    production authorization/concurrency/operations need separate validation.

## Legacy application workflow

- **What does `POST /api/bugs` use?** It preserves the original application
  pipeline in `src/app/pipeline.py`, the legacy `src/ml` recommender and the
  existing application developer directory. The directory contains
  synthetic.example records; it is separate from JDT profiles and history.
- **Can the legacy synthetic metrics be reported as JDT results?** No. Any
  legacy or synthetic benchmark numbers are historical application-path
  evidence and must be labeled accordingly. The JDT metrics are in
  `docs/member2_phase7_final_evaluation.md`.
- **Does the legacy scorer have workload logic?** Yes, its historical scoring
  path includes its own workload handling. That does not provide workload
  values for JDT candidates and is not applied to JDT rankings.
