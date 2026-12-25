# BugWise: Explainable and Recency-Aware Intelligent Bug Assignment System

BugWise contains an end-to-end bug triage application and a separate, dataset-specific Member 2 research pipeline. Their model implementations and evaluation results must be read separately. The current Member 2 JDT experiment uses verified assignments to rank developers; it is not the same model as the legacy `src/ml` application recommender described below.

## Project overview

BugWise addresses the difficulty of routing software bug reports to
knowledgeable developers when reports vary in detail and developer expertise
changes over time. Its goal is to provide an explainable, recency-aware
shortlist that supports a human triager. The JDT workflow ranks only the
verified 79-developer JDT roster; it does not automatically assign bugs or
claim that every target developer can be covered.

Project objectives are to (1) represent bug text and metadata for ranking,
(2) use temporally eligible verified assignment history for expertise and
recency, (3) expose model and evidence explanations with their score meanings,
(4) integrate the JDT recommender into the FastAPI/React app while preserving
the legacy route, and (5) evaluate recommendations on a chronological
holdout, including targets outside the known roster.

## Current Member 2 JDT ML pipeline

The current Member 2 workflow lives under `ml_model/` and uses the JDT primary dataset at `data/raw/jdt_training_primary.csv` (33,246 source rows: 1,651 `known_entry` and 31,595 `provisional`). Only verified `known_entry` assignments enter supervised training and history. Its leakage-aware chronological split contains 1,298 training bugs and 331 holdout bugs; 22 pre-cutoff rows are excluded because their assignment labels were not available by the cutoff.

- **Phase 2:** training-only title/description TF-IDF with Logistic Regression, LinearSVC, and Random Forest baselines.
- **Phase 3:** strictly prior verified assignment features for component expertise, recency, activity windows, and historical bug-text similarity.
- **Phase 4:** selected combined candidate-pair LinearSVC using title/description TF-IDF, bug metadata, and temporal candidate features. The candidate roster is fixed at 79 training developers.
- **Phase 5:** `ml_model.developer_recommender.recommend_developers` uses the saved Phase 4 LinearSVC model at `models/jdt_phase4/combined_linear_svm.joblib` and verified history at `data/processed/jdt_known_entry_train.csv`.
- **Explainability:** additive grouped feature contributions reconstruct the raw LinearSVC decision margin. This is neither SHAP/LIME attribution nor a probability; no calibration is applied.
- **Phase 7:** on 331 chronological holdout bugs, Phase 4 and Phase 5 each achieved overall Top-1 11.78%, Top-3 19.94%, Top-5 21.75%, and MRR 0.1841. Phase 5 matched Phase 4's full ranking on all 331 bugs.

The holdout has 143 targets from the training roster and 188 targets outside it. Those 188 are unavoidable misses for the fixed 79-developer roster and remain in the overall metrics denominator. See [`ml_model/README.md`](ml_model/README.md), [the Member 2 Phase 7 report](docs/member2_phase7_final_evaluation.md), and `data/processed/jdt_phase7_*` for the verified workflow and results.

The repository also contains a separate SBERT comparison experiment under `src/ml/sbert_experiments.py`; SBERT is not the selected Member 2 Phase 4/5 model.

## Current integrated JDT application

The JDT serving path is additive and separate from the legacy application
workflow described below:

```text
React JDT form
  → FastAPI POST /api/jdt/bugs
  → JDT request validation and verified registry
  → Member 2 saved Phase 4 LinearSVC recommender (79 candidates)
  → Member 3 final_rank_jdt (preserves Member 2 order)
  → SQLite bug and recommendation records, including explanation JSON
  → React JDT result and saved bug detail
```

`GET /api/jdt/developers` and
`GET /api/jdt/developers/{developer_id}` serve profiles from the verified JDT
registry and training history. They do not read the legacy synthetic developer
directory. JDT recommendation rows keep their JDT IDs in the existing
recommendations table and do not require a synthetic developer row. Workload is
unknown and is not used for JDT ranking.

The JDT endpoint accepts `product` (`JDT`), one of `APT`, `Core`, `Debug`,
`Doc`, `Text`, `UI`, a title, description, severity (`blocker`, `critical`,
`enhancement`, `major`, `minor`, `normal`, `trivial`) and priority (`P1`–`P5`).
It generates the prediction timestamp on the server. The Member 2
`ml_score` is an **uncalibrated LinearSVC decision margin**, not a probability.
Member 3's `final_score` is **ordinal rank utility (not probability)** and
retains the original Member 2 candidate order. Its separate confidence field is
**heuristic evidence support (uncalibrated)**, not a probability.

The legacy `POST /api/bugs` route still uses `src/app/pipeline.py` and the
legacy `src/ml` recommender. It continues to use the existing application
developer directory, which includes synthetic.example records. JDT requests
must use `/api/jdt/bugs`; the two paths are not interchangeable.

### Informational live JDT workload

The JDT recommendation page loads workload through `GET /api/jdt/workload`.
The explicit refresh action calls `POST /api/jdt/workload/refresh`. These
authenticated endpoints use a separate read-only service that verifies the
`JDT` product and roster identities with Eclipse Bugzilla before querying
`/rest/bug`. The service matches the roster's email-shaped developer IDs to
Bugzilla login/email identities, counts a bug only when Bugzilla reports
`is_open: true` and an empty resolution, and does not infer a status from a
hard-coded list of workflow state names.

Successful snapshots are cached for 15 minutes; failed attempts are cached for
30 seconds to avoid repeated requests while the service is unavailable. The
display-only thresholds are **Low: 0–4**, **Medium: 5–9**, and **High: 10 or
more** open JDT bugs. These are transparent UI bands, not organization-calibrated
capacity estimates and not recommendation inputs. Unmatched identities,
incomplete responses, rate limits, and API failures display **Unavailable**,
never a synthetic zero. “Last updated” is the time this application fetched a
successful snapshot; “Last checked” also appears when the result is unavailable.

The current integration uses Bugzilla's public API without credentials.
Consequently, figures describe only bugs visible to that API; access-controlled
bugs may not be exposed. A live response that cannot be parsed or verified
produces an unverified snapshot with unavailable counts. Workload is entirely
separate from the Phase 4 LinearSVC and JDT ranking/scoring path.

### Owner administrator setup

Administrator status belongs to an existing verified account and is stored
separately from its developer identity. Sign in with the owner's existing
account email and password; the authenticated identity is shown by
`GET /api/auth/me` (or the account menu). The configured
`auth.login_account_email` value is a login setting and does not itself grant
administrator access.

For the first administrator, run this one-time bootstrap from the project root
with the same database configuration used by the running application:

```powershell
.\.venv\Scripts\python.exe -m scripts.bootstrap_admin
```

The command first prints the resolved database path, a read-only status for
owner user ID 3, and the existing administrators' user IDs, email addresses,
verification statuses, and administrator statuses. Run it in the same process
environment and working directory as the app. It prints no credentials or
unrelated user details.

For a lookup that must never enter a promotion or transfer prompt, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.bootstrap_admin --list-admins
```

For local owner recovery when the existing administrator is inaccessible, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.bootstrap_admin --recover-owner
```

The CLI requires typing the full resolved application database path, target
account ID `3`, and the exact phrase `RECOVER OWNER ADMIN 3`. It rejects any
other target or database path, verifies that account 3 already exists and is
verified, promotes that account in one transaction, and reads back
`is_admin=true` before commit. Any failure rolls back. Existing administrators
remain active; the application's persisted per-account role design permits
multiple administrators. The command does not request passwords or create an
HTTP recovery endpoint. It changes no account credentials, developer mappings,
or other application records.

Enter the exact existing owner account email and its current password at the
prompts, then type `GRANT ADMIN`. The script verifies the password against the
stored hash, requires the account to be verified, refuses to create a missing
database or account, and only works when the database has no administrator.
It changes only that account's `is_admin` flag; passwords, mappings, sessions,
reports, recommendations, and other records are untouched. If an administrator
already exists, that administrator can grant the verified owner account access
from Developer mappings. After bootstrap, sign out and back in to refresh the
administrator navigation.

Administrator privileges do not create a developer mapping. From Developer
mappings, an administrator can review existing accounts and developer records
and map an account to the correct existing developer identity. Administrator
APIs check the persisted role on every request; ordinary authenticated users
receive `403` for these routes. The assignments area provides bug assignments
and assignment history.

Administrator access alone does not authorize accepting as a developer.
Every account, including an administrator, must have an explicit mapping to
the developer identity it represents; acceptance is limited to that identity.

## Technologies

- Python, scikit-learn, pandas, joblib and TF-IDF for preprocessing and model
  inference.
- FastAPI and Pydantic for HTTP endpoints and request validation.
- SQLite for submitted bugs, recommendations, and serialized explanation
  provenance.
- React and Vite for the browser interface.
- Pytest for Python test suites.

## API routes

| Route | Purpose |
|---|---|
| `POST /api/jdt/bugs` | Validate a public JDT report, rank the verified JDT roster, and persist the bug and returned recommendations. |
| `POST /api/jdt/related-bugs` | Return SBERT-ranked related JDT reports independently of developer recommendations. |
| `GET /api/jdt/developers` | List verified JDT developers and registry-backed profile fields. |
| `GET /api/jdt/developers/{developer_id}` | Retrieve one verified JDT profile; unknown IDs return 404. |
| `GET /api/jdt/workload` | Return the cached informational Bugzilla workload snapshot for the verified JDT roster. |
| `POST /api/jdt/workload/refresh` | Explicitly refresh the informational JDT workload snapshot. |
| `POST /api/bugs` | Legacy application submission path; preserves its existing response and recommender behavior. |
| `GET /api/bugs` and `GET /api/bugs/{bug_id}` | Browse stored reports and their saved recommendations. |
| `GET /api/recommendations/{bug_id}` | Retrieve saved recommendation and explanation records. |

The API's OpenAPI page is available at `/docs` while FastAPI is running.

### JDT semantic related-bug retrieval

`POST /api/jdt/related-bugs` is authenticated and accepts a title, optional
description, optional component, and optional `source_bug_id`. The server sets
the query timestamp. Results are related-bug rankings, not confirmed duplicate
classifications; `raw_cosine_similarity` is the SBERT cosine value, while
`contextual_ranking_score` is a separate ranking signal and neither is a
probability. The JDT LinearSVC recommendation path and its TF-IDF features do
not call this endpoint.

Build the JDT SBERT index explicitly from
`data/processed/jdt_known_entry_train.csv`:

```powershell
.\.venv\Scripts\python.exe scripts\build_jdt_sbert_index.py
```

The versioned index is stored under
`data/processed/jdt_sbert_related/v1/`. Each complete build is published as an
immutable generation, and an atomic `CURRENT` pointer selects the active one.
The API never builds or refreshes the index; it returns service unavailable
when the index is missing, incompatible, or stale. Rebuild it after the
verified JDT training corpus changes. Retrieval includes only rows whose
`assignment_time` is strictly earlier than the server-generated query time and
excludes `source_bug_id` when supplied.

## Legacy application pipeline (`src/ml`)

The following application architecture and implementation details are retained as historical/legacy documentation. They describe the separate `src/ml` pairwise Random Forest application pipeline and should not be read as the Member 2 JDT model, its metrics, or a current Member 2 result.

BugWise is an end-to-end intelligent bug triage and developer assignment system. The legacy application combines five signals:
1. **Developer Domain Expertise:** Component and product-level historical fix counts with time-decay recency weighting.
2. **Similar Bug History:** TF-IDF text similarity over historical resolved issues.
3. **Recent Developer Activity:** Exponential decay on developer activity timestamps (`exp(-days / 180)`).
4. **Current Workload Awareness:** Capacity-based workload penalty with explicit handling of unknown workload.
5. **Machine Learning Relevance (legacy `src/ml` path):** Pairwise application classifier. This documentation's historical probability output does not describe Member 2's LinearSVC margins.

Each recommendation produces an explainable shortlist with granular numeric evidence and natural-language explanations dynamically generated from computed features.

---

## 1. System Architecture

```text
Bug Report Input (Title, Description, Product, Component, Severity, Priority)
   │
   ├──> Member 1 (`src/bugsim/`): Text Normalization & TF-IDF Similarity Retrieval
   │       └──> Extracts top similar historical bugs from `data/processed/tfidf.joblib`
   │
   ├──> Member 2 (`src/ml/`): Developer Profiles & ML Scoring
   │       └──> Computes pairwise features, predicts assignment probabilities via `ml_model.joblib`
   │
   ├──> Member 3 (`src/scoring/`): Multi-Criteria Ranking & Research Gaps
   │       ├──> Gap 1: Time-decayed component expertise
   │       ├──> Gap 2: Workload capacity penalty & inactivity detection
   │       ├──> Gap 3: Cold-start fallback (commit history, code ownership, description similarity)
   │       └──> Gap 4: Heuristic/calibrated confidence scoring
   │
└──> Member 4 (`src/app/` & `frontend/`): Integration, Persistence & Visualization
            ├──> Evidence-based natural-language explanation synthesis
            ├──> SQLite (`data/bugwise.db`) persistence
            ├──> FastAPI REST endpoints (`/api/bugs`, `/api/developers`, `/api/dashboard`)
            └──> React 18 / Vite triage dashboard with signed-session authentication
```

```mermaid
flowchart TD
    subgraph Client ["Frontend (React 18 + Vite)"]
        UI[Triage Dashboard & Bug Submission Form]
        DEV_VIEW[Developer Profiles & Workload Directory]
        HIST[Bug History & Detailed Evidence View]
        AUTH[Signed-session Login]
    end

    subgraph Backend ["Backend API (FastAPI)"]
        API[FastAPI Application: src/app/main.py]
        PIPE[Orchestrator: src/app/pipeline.py]
        DB[(SQLite: data/bugwise.db)]
    end

    subgraph Pipeline ["Intelligent Recommendation Pipeline"]
        SIM[TF-IDF Bug Similarity: src/bugsim/similarity.py]
        ML[ML Pairwise Recommender: src/ml/recommender.py]
        SCORE[Multi-Factor Scoring Engine: src/scoring/engine.py]
        EXP[Dynamic Explanation Generator: src/app/explain.py]
    end

    AUTH --> UI
    UI -->|POST /api/bugs| API
    DEV_VIEW -->|GET /api/developers| API
    HIST -->|GET /api/bugs| API
    API --> PIPE
    PIPE --> SIM
    PIPE --> ML
    SIM --> SCORE
    ML --> SCORE
    SCORE --> EXP
    EXP --> PIPE
    PIPE --> DB
    PIPE --> API
    API --> UI
```

---

## 2. Implementation of the Four Research Gaps

### Gap 1: Changing Developer Expertise (Time-Aware Expertise)
- **Time Decay Formulation:** BugWise applies exponential time decay $\exp(-\Delta t / 180)$ to each developer's historical bug fixes, where $\Delta t$ is the age in days since resolution.
- **Recency-Weighted Expertise:** Developers with recent fixes in the target component receive significantly higher temporal expertise scores than developers whose contributions occurred years ago.
- **Updated Developer Expertise Score:** Evaluated via `temporal_component_resolved_count` and integrated into the final expertise score:

  $$
  \text{Expertise} = 0.65 \times \text{ML\_Relevance} + 0.35 \times \min(1.0, \frac{\text{Temporal\_Component\_Count}}{5.0})
  $$

### Gap 2: Recent Activity and Workload Awareness
- **Active Workload Tracking:** Estimates current workload from open issues (`status not in ('RESOLVED', 'VERIFIED', 'CLOSED')`).
- **Capacity Penalty Decay:** Applies a reciprocal capacity decay:

  $$
  \text{Workload\_Factor} = \frac{1}{1 + \frac{\text{open\_bug\_count}}{\text{capacity}}}, \quad \text{capacity} = 10
  $$
  Developers with excessive workloads (>10 open bugs) are heavily penalized, while manageable workloads receive favorable factors.
- **Unknown Workload Handling:** When workload tracking is unavailable (e.g. external contributors), it is assigned a documented neutral factor of $0.80$ (`status = "unknown"`) rather than fabricating data or assuming zero load.
- **Inactivity Categorization:** Developers are categorized by recency tier (`very_recent` $\le 30$d, `recent` $\le 90$d, `moderate` $\le 180$d, `low` $\le 365$d, `inactive_outdated` $> 365$d).

### Gap 3: Limited Historical Information (Cold Start Recommendation)
- **Zero-History Developer Safety:** The recommendation pipeline supports arbitrary candidate rosters, safely handling developers with zero prior resolved bugs without crashing.
- **Hierarchical Fallbacks:** When a developer has fewer than 3 historical fixes:
  1. `commit_history`: Uses repository commit volume if available.
  2. `code_ownership`: Checks component ownership declarations.
  3. `component_profile`: Checks for initial component fixes.
  4. `description_similarity`: Uses cosine similarity between bug description TF-IDF and available technical descriptions.
- **Transparent Flagging:** Sets `cold_start_flag = 1.0` and flags `manual_review` only if zero evidence signals can be discovered.

### Gap 4: Limited Recommendation Transparency (Explainability)
- **Transparent Output Contract:** For every recommendation, the system provides:
  - Developer ID and full Name.
  - Final recommendation score (weighted composite).
  - Explicit component breakdown: `expertise_score`, `recent_activity_score`, `workload_score`, `bug_similarity_score`, `confidence_score`.
  - Confidence status (`recommended`, `low_confidence`, `manual_review`).
- **Dynamic Natural-Language Explanations:** Explanations are synthesized dynamically from computed features rather than static templates.
  *Example:*
  > "This developer is recommended because of strong expertise in component 'ui' (14 resolved bugs, recency-weighted: 6.2), previously resolved 3 similar bug(s) (similarity 0.38), active within 6 months (124 days ago), with manageable workload (3 open bugs)."

---

## 3. Machine Learning and Recommendation Pipeline

1. **Bug Ingestion:** Normalizes raw bug dictionaries or API submissions (`src/bugsim/preprocess.py`).
2. **Text Preprocessing:** HTML tag stripping, stack trace filtering, lowercasing, and whitespace normalization.
3. **Similarity Retrieval:** TF-IDF index retrieves top 10 similar resolved bugs, excluding the query bug.
4. **Candidate Feature Extraction:** Assembles 10 numeric pairwise features: `tfidf_sim`, `component_resolved_count`, `product_resolved_count`, `component_match`, `product_match`, `similar_bug_hits`, `similar_bug_max_sim`, `severity_encoded`, `priority_encoded`, `days_since_last`.
5. **Feature Selection:** Adaptive mutual information + tree importance selection via GroupKFold CV.
6. **ML Probability Estimation:** 300-tree RandomForestClassifier outputs assignment probability.
7. **Scoring Combination:**

   $$
   \text{Final\_Score} = 0.40 \times \text{Expertise} + 0.20 \times \text{Similar\_Bug} + 0.20 \times \text{Recency} + 0.20 \times \text{Workload}
   $$
8. **Confidence & Explanations:** Computes evidence coverage confidence and synthesizes explanations.
9. **Persistence & Return:** Stores results in SQLite and returns Top-K recommendations to the user.

---

## 4. Legacy Model Evaluation Results (Historical)

The following table is retained from the earlier application/synthetic validation documentation. It is not the Member 2 JDT Phase 7 evaluation and must not be cited as current JDT performance. See the Member 2 summary above for the verified JDT results.

Evaluation executed across 374 chronological test bugs on the synthetic validation benchmark (and held-out Eclipse JDT partitions):

### Chronological Ranking Comparison (`docs/member2/model_comparison.md`)

| Model | Evaluated Bugs | Precision@1 | Recall@1 | Precision@3 | Recall@3 | Precision@5 | Recall@5 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (300 trees)** | 374 | 0.1578 | 0.1578 | 0.1408 | 0.4225 | 0.1214 | 0.6070 | 0.3559 | 0.3559 |
| **Logistic Regression** | 374 | 0.1765 | 0.1765 | 0.1604 | 0.4813 | 0.1364 | 0.6818 | 0.3889 | 0.3889 |
| **Full BugWise Pipeline** | 352 | 0.1705 | 0.1705 | 0.1487 | 0.4460 | 0.1312 | 0.6562 | 0.3767 | 0.3767 |
| **Component History Baseline** | 374 | 0.1711 | 0.1711 | 0.1729 | 0.5187 | 0.1380 | 0.6898 | 0.3911 | 0.3911 |
| **Popularity Baseline** | 374 | 0.1337 | 0.1337 | 0.1230 | 0.3690 | 0.1118 | 0.5588 | 0.3253 | 0.3253 |

### Duplicate Bug Detection Performance (`docs/member1/duplicate_detection_results.md`)

| Threshold | Precision | Recall | F1-Score |
|---:|---:|---:|---:|
| 0.50 | 0.9526 | 1.0000 | 0.9757 |
| 0.60 | 0.9690 | 1.0000 | 0.9843 |
| 0.70 | 0.9792 | 1.0000 | 0.9895 |
| 0.80 | 0.9983 | 0.9386 | 0.9675 |

---

## 5. Test status

On 2026-11-28, the scoped Phase 9 regression command covering JDT registry,
adapter, scoring, JDT API, legacy API/scoring, and `tests/ml` completed with
**107 passed and 1 pytest configuration warning**. The 55 tests under
`tests/ml` are included in that total. This was a selected test run, not the
entire project suite. A previous full pytest collection reported 10 errors in
unrelated service-dependent checks requiring ports 8002, 8003, 5173 and 5174;
the full project suite is not established as passing. Browser end-to-end
testing was not performed.

Run the scoped regression suite from the repository root:

```powershell
$bugwiseTestTemp = Join-Path $env:TEMP ("bugwise-tests-" + [guid]::NewGuid().ToString("N"))
.\.venv\Scripts\python.exe -m pytest tests/app/test_jdt_registry.py tests/app/test_jdt_adapter.py tests/scoring/test_jdt_scoring.py tests/app/test_jdt_api.py tests/app/test_api.py tests/scoring/test_scoring.py tests/ml -q -p no:cacheprovider -o addopts= --basetemp $bugwiseTestTemp
```

The earlier test list below is retained as historical context and must not be
combined with the Phase 9 count.

Run the complete test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest
```

### Earlier recorded test run (74 passed, 0 failed; historical)
- `tests/app/test_api.py`: 3 passed (database idempotency, API routes, stored recommendation persistence).
- `tests/bugsim/test_preprocess.py`: 2 passed (HTML stripping, UTC ISO timestamps, schema normalization).
- `tests/bugsim/test_similarity.py`: 1 passed (TF-IDF similar bug retrieval).
- `tests/integration/test_research_gaps.py`: 7 passed:
  - `test_gap1_temporal_expertise_decay`
  - `test_gap2_workload_penalties_and_unknown_handling`
  - `test_gap2_activity_categorization`
  - `test_gap3_cold_start_fallback_mechanisms`
  - `test_gap3_ranking_with_unseen_candidate_developer`
  - `test_gap4_synthesized_explanations_from_actual_features`
  - `test_end_to_end_api_recommendation_contains_all_gap_fields`
- `tests/ml/`: 33 passed (developer profiles, pair features, chronological JDT modeling, recommender).
- `tests/scoring/test_scoring.py`: 8 passed (recency decay, workload factor, cold start fallbacks, confidence boundaries, weight contracts).
- `tests/unit/`: 20 passed (ranking metrics, text cleaning, schemas).

---

## 6. How to Run Locally

### Prerequisites
- Python 3.11+
- Node.js 18+ and npm

### 1. Environment Setup
```powershell
# Create and activate Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install Python dependencies
pip install -r requirements.txt

# Install Frontend dependencies and build assets
cd frontend
npm.cmd install
npm.cmd run build -- --configLoader runner
cd ..
```

### 2. Use the existing JDT model

The saved Phase 4 artifact and verified JDT history are expected to be present
in the repository. Normal application startup loads these existing artifacts;
it does not train the model. Do not run data generation or training scripts
when preparing a serving/demo run. To execute a fresh training/evaluation
workflow, use the phase-specific commands documented in `ml_model/README.md`;
those commands intentionally change generated model/evaluation files and are
outside the serving instructions here.

For the demo, point the app at a temporary SQLite database so the demonstration
does not add rows to the existing `data/bugwise.db`:

```powershell
# In PowerShell, from the repository root. Keep this variable in the backend terminal.
$env:BUGWISE_DB = Join-Path $env:TEMP ("bugwise-jdt-demo-" + [guid]::NewGuid().ToString("N") + ".db")
```

`BUGWISE_DB` may be an absolute path; relative paths are resolved from the
repository root, regardless of the backend process's working directory. The
default database remains `data/bugwise.db`.

### 3. Start the application

Terminal 1, from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.app.main:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2, from `frontend`:

```powershell
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

Before starting the backend, configure authentication in the same PowerShell
terminal. The account email is set by `auth.login_account_email` in
`config.yaml`; do not store the password or session secret in that file:

```powershell
$env:DEVMATCH_ADMIN_PASSWORD_HASH = & .\.venv\Scripts\python.exe scripts\set_password.py
$rng = [Security.Cryptography.RandomNumberGenerator]::Create()
$bytes = New-Object byte[] 32
$rng.GetBytes($bytes)
$env:DEVMATCH_SESSION_SECRET = [Convert]::ToBase64String($bytes)
$rng.Dispose()
```

The password prompt is hidden and the script prints only a salted PBKDF2 hash.
Keep the session secret and generated hash in environment variables; never
commit them. The backend uses an HttpOnly, SameSite=Lax session cookie with an
eight-hour default lifetime.

Open `http://127.0.0.1:5173` and sign in with the configured account.

### Google Sign-In (local development)

The backend implements Google OAuth 2.0 Authorization Code flow with OpenID
Connect. In Google Auth Platform, create a **Web application** OAuth client and
add this exact **Authorized redirect URI**:

```text
http://127.0.0.1:8000/auth/google/callback
```

Set these variables in the backend process environment. Keep the client secret
server-side; do not put it in React/Vite variables or commit a real value:

- `GOOGLE_CLIENT_ID`
- `GOOGLE_CLIENT_SECRET`
- `GOOGLE_REDIRECT_URI` — set to the callback URI above exactly

The authorization starts at `/auth/google/login`, which the Vite dev server
proxies to FastAPI. The callback validates state, PKCE, the OIDC nonce, Google's
ID-token signature, issuer, audience, expiration, and verified email before
creating or reusing an account in `auth_users` and setting the normal signed
session cookie. `GOOGLE_CLIENT_SECRET` is used only by the backend token
exchange. The `.env.example` file contains placeholders only; the app reads
process environment variables and does not automatically load `.env` files.

### Registration, email verification, and password recovery

New accounts are stored in the existing SQLite database and remain unable to
sign in until their email address is verified. Registration and password
recovery send one-time links through the existing Resend HTTP API. Configure
these variables in the backend process; do not put real values in
`config.yaml` or commit them:

- `DEVMATCH_PUBLIC_BASE_URL` — canonical application origin used to construct
  links (HTTPS in production; localhost HTTP is allowed for development).
  Links are never built from request Host headers.
- `RESEND_API_KEY`
- `RESEND_FROM_EMAIL`

Verification links expire after 24 hours; password-reset links expire after
30 minutes. Only SHA-256 token digests are stored in SQLite, and tokens or
token-bearing links are not logged. The legacy OTP endpoints and tables remain
temporarily for compatibility; new registration and recovery requests use
links. The existing React login page still needs a separate update to consume
the link fragments and call the new routes.

To build the frontend from its directory:

```powershell
npm.cmd run build -- --configLoader runner
```

---

## 7. Legacy application example (historical)

The following sample and result demonstrate the separate legacy `/api/bugs`
path and its synthetic application developer data. They are **not** a JDT
recommendation, current JDT evaluation, or a substitute for the JDT demo in
[`docs/member4/demo_flow.md`](docs/member4/demo_flow.md).

### Sample Input Payload (`POST /api/bugs`)
```json
{
  "product": "platform",
  "component": "ui",
  "severity": "major",
  "priority": "p1",
  "title": "Toolbar state is lost after switching workspaces",
  "description": "The workbench toolbar layout resets to default when switching between different workspace folders."
}
```

### Actual Recommendation Output (Top-1 Developer)
```json
{
  "rank": 1,
  "developer_id": "drew.wilson@synthetic.example",
  "name": "Drew Wilson",
  "final_score": 0.2417,
  "confidence_score": 0.1958,
  "status": "manual_review",
  "expertise_score": 0.2497,
  "recent_activity_score": 0.2131,
  "workload_score": 0.1020,
  "bug_similarity_score": 0.3939,
  "summary_explanation": "This developer is recommended because of strong expertise in component 'ui' (14 resolved bugs, recency-weighted: 1.7), previously resolved 3 similar bug(s) (similarity 0.39), with heavy current workload (88 open bugs, penalty applied).",
  "components": {
    "expertise": 0.2497,
    "similar_bug": 0.3939,
    "recency": 0.2131,
    "workload": 0.1020,
    "ml": 0.1958
  },
  "explanations": [
    {
      "text": "Has resolved 14 bugs in this component",
      "feature": "component_resolved_count",
      "value": 14.0
    },
    {
      "text": "Recency-weighted component expertise: 1.75",
      "feature": "temporal_component_resolved_count",
      "value": 1.7485
    },
    {
      "text": "Previously resolved 3 similar bugs",
      "feature": "similar_bug_hits",
      "value": 3.0
    },
    {
      "text": "Heavy workload penalty applied (88 open bugs)",
      "feature": "open_bug_count",
      "value": 88.0
    },
    {
      "text": "Bug text aligns with developer expertise (similarity 0.18)",
      "feature": "tfidf_sim",
      "value": 0.1753
    }
  ]
}
```
