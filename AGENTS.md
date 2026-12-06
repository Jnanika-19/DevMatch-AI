# BugWise Engineering Contracts

This repository root is the BugWise root. Python packages live under `src/`; do not create another nested project directory. The earlier `ml_model/`, `scoring_engine/`, `backend/`, `database/`, and `bug_similarity/` folders are retained as compatibility/documentation work; new runtime interfaces live in `src/`.

## Shared rules
- Randomness uses seed 42.
- Never report synthetic-data metrics as real Eclipse performance. Synthetic data must carry `dataset_label: SYNTHETIC` in JSON and be identified in docs and outputs.
- Keep raw files under `data/raw/`; these are ignored by Git. Database and fitted artifacts are generated locally and ignored.
- The canonical bug record fields are `bug_id, product, component, severity, priority, title, description, created_at, resolved_at, status, resolution, assignee, dupe_of`.
- Timestamps are ISO 8601 UTC strings. Missing resolution time is SQL NULL.
- Bug history rows with different status/time/content remain in Parquet. The SQLite `bugs` table stores the latest snapshot per integer `bug_id` because its shared schema requires `bug_id` as the primary key.
- API responses and database contracts are shared; coordinate schema changes across all modules.

## Interfaces
- `src/bugsim/similarity.py`: `find_similar(title, description, product, component, top_k=10) -> list[dict]`; each result has `bug_id, similarity, assignee, resolution, resolved_at, component` and is resolved/verified/closed only.
- `src/ml/recommender.py`: `recommend(bug, similar_bugs, top_k=20) -> list[dict]`; each item has `developer_id, relevance_score, feature_evidence`; evidence is numeric only.
- `src/scoring/engine.py`: `final_rank(candidates, bug, similar_bugs, workload, top_k=5, now=None) -> list[dict]`; items contain `developer_id, final_score, confidence, status, components, feature_evidence`.
- `src/app/main.py`: FastAPI routes are `POST /api/bugs`, `GET /api/bugs`, `GET /api/bugs/{id}`, `GET /api/developers`, `GET /api/developers/{id}`, and `GET /api/dashboard`.

## Database schema
SQLite is `data/bugwise.db`. Tables: `bugs`, `developers`, `developer_component_stats`, `workload`, and `recommendations`. See `src/app/db.py`; `init_db()` must be idempotent.

## Evidence and confidence
- Explanations may only cite numeric `feature_evidence` actually computed for that candidate.
- Workload NULL means unknown and receives a neutral factor, never zero load.
- Cold-start candidates with no fallback evidence are manual review.
- Calibrated confidence is used only if calibration data is available; otherwise use the documented evidence-count heuristic.
