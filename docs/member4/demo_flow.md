# BugWise Demonstration Script

This walkthrough exercises the current JDT-specific application path. It uses
the existing saved Phase 4 model and verified JDT history. It does not retrain
the model. The API writes the submitted bug and recommendations to SQLite, so
the walkthrough points the app at a fresh temporary database rather than the
existing application database.

## Before the demonstration

From the repository root, make sure the virtual environment, dependencies,
saved model and JDT training-history files are present. Use two PowerShell
terminals.

### Terminal 1: temporary database and backend

```powershell
Set-Location "C:\Users\gnanika\Desktop\Explainable and Recency-Aware Intelligent Bug Assignment System\Explainable-and-Recency-Aware-Intelligent-Bug-Assignment-System"
$env:BUGWISE_DB = Join-Path $env:TEMP ("bugwise-jdt-demo-" + [guid]::NewGuid().ToString("N") + ".db")
.\.venv\Scripts\python.exe -m uvicorn src.app.main:app --reload --host 127.0.0.1 --port 8000
```

Leave this terminal running. The `BUGWISE_DB` environment variable applies to
this backend process only. FastAPI creates the temporary database when it
starts. The JDT roster and histories still come from verified project data;
they are not copied from the legacy SQLite developer directory.

### Terminal 2: frontend

```powershell
Set-Location "C:\Users\gnanika\Desktop\Explainable and Recency-Aware Intelligent Bug Assignment System\Explainable-and-Recency-Aware-Intelligent-Bug-Assignment-System\frontend"
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`. If the frontend displays its demo login, it is a
client-side demo screen; it is not backend authentication. Browser end-to-end
testing has not been verified, so this document is a manual demonstration
guide, not a claim that a browser run has passed.

## Demo steps

1. Open the JDT bug assignment screen. The product is fixed to JDT.
2. Select component `Core`, severity `major`, and priority `P2`.
3. Enter the sample title and description below. The UI does not send a
   client-generated prediction timestamp.
4. Select Top-K `3` and submit. The backend generates the timestamp, asks
   Member 2 to rank all 79 verified candidates, passes the full ranking to
   Member 3, then returns the first three in the same order.
5. Review the rank utility, LinearSVC margin, heuristic evidence support,
   candidate history status, model contribution groups, evidence and
   explanation text. Workload should display as unknown.
6. Open the JDT developer directory and inspect a profile. Fields are sourced
   from verified JDT assignment history. Then open the submitted item from
   history to demonstrate saved recommendation retrieval.
7. Optionally inspect `http://127.0.0.1:8000/docs` for the API routes. Stop the
   frontend and backend after the presentation. The temporary DB file can be
   removed manually later if desired.

## Sample JDT report

The body sent to `POST /api/jdt/bugs?top_k=3` is:

```json
{
  "product": "JDT",
  "component": "Core",
  "title": "Null pointer exception while resolving generic method",
  "description": "The Java compiler reports a null pointer exception while resolving a generic method invocation in a nested type. The problem started after updating the project dependencies.",
  "severity": "major",
  "priority": "P2"
}
```

There is no timestamp field in the public request. Do not change `Core` to
`compiler`: no verified mapping between those component names exists. Other
supported JDT components are `APT`, `Debug`, `Doc`, `Text`, and `UI`.

## Expected recommendation example

The following values are from a read-only inference of the sample report on
2026-11-29 using the currently saved Phase 4 model and the verified 79-person
roster. It is a sample inference, not a holdout evaluation result or a promise
that future predictions will have identical recency fields. The model ranks
candidates by its decision margins; Member 3 preserves that order.

| Rank | Developer ID | Ordinal rank utility | LinearSVC margin (uncalibrated) | Heuristic evidence support (uncalibrated) | History status | Workload |
|---:|---|---:|---:|---:|---|---|
| 1 | `frederic_fusier@fr.ibm.com` | 1.0000 | -10.7351 | 0.75 | has component history | unknown |
| 2 | `Olivier_Thomann@ca.ibm.com` | 0.9872 | -10.7376 | 0.75 | has component history | unknown |
| 3 | `kent_johnson@ca.ibm.com` | 0.9744 | -10.7709 | 0.75 | has component history | unknown |

For the first result, verified evidence included 54 prior assignments, 50 in
`Core`, and a last component assignment about 6083 days before the prediction
time. The returned text says it has 50 verified prior assignments in Core and
reports the elapsed time. These are training-history facts, not current
availability or workload.

The first result's grouped additive margin contributions were approximately:

| Group | Contribution |
|---|---:|
| Title TF-IDF | 0.2093 |
| Description TF-IDF | 0.0051 |
| Bug metadata | -0.9200 |
| Developer expertise/recency | -9.6979 |
| Intercept | -0.3317 |
| Reconstructed margin | -10.7351 |

The group values plus the intercept reconstruct the raw decision margin
(within floating-point tolerance). A negative margin is valid; it is not a
negative probability. Its ordering among candidate margins determines rank.

## How to explain the ranking and confidence

- **Rank:** Member 2 provides a candidate order based on the saved LinearSVC
  model. Member 3 preserves this order; it does not rerank by evidence,
  confidence, or workload.
- **Ordinal rank utility:** `1 - (rank - 1) / 78`. It is a rank-derived
  display score, not a probability or model confidence.
- **LinearSVC decision margin:** the raw `decision_function` margin, labeled
  uncalibrated. It must not be described as probability or shown as a percent.
- **Heuristic evidence support:** `0.25 * (I(history_count > 0) +
  I(component_count > 0) + I(days_since_last_component is not null) +
  I(similar_bug_count > 0))`. Missing values contribute zero. Its range is
  0 to 1, but it is **uncalibrated evidence coverage, not a probability of a
  correct assignment**. For the sample first candidate, history, component,
  and recency evidence are present while similar-bug count is zero, giving
  `0.75`.
- **History status:** zero verified historical assignments means true
  cold-start. A positive verified history count with zero assignments in the
  submitted component means a known developer with no history in that
  component.
- **Workload:** unknown/null. Synthetic application workload is not used for
  JDT recommendations.

## Evaluation results to cite

For the separate 331-bug chronological Phase 7 holdout, overall Phase 4 and
Phase 5 metrics were Top-1 **11.78%**, Top-3 **19.94%**, Top-5 **21.75%**, and
MRR **0.1841**. The API ranking matched Phase 4 for all 331 bugs. These overall
results include 188 test targets outside the fixed 79-developer roster; those
targets are unavoidable misses in the closed-roster setup. The 143 seen-target
cohort is also reported separately, but must not be substituted for overall
performance. See
[`docs/member2_phase7_final_evaluation.md`](../member2_phase7_final_evaluation.md).

## Legacy application path (optional comparison)

The existing non-JDT bug screen uses `POST /api/bugs` and the legacy
`src/app/pipeline.py` / `src/ml` workflow. It uses the legacy application
directory and has a separate response contract. Its historical synthetic
example in the README is not a JDT output and its metrics are not JDT model
results. Keep the comparison brief so it does not imply the two developer
rosters or histories are shared.
