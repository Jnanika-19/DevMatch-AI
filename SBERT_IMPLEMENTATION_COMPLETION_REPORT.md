# SBERT Implementation Completion Report

## Repository state inspected

- Branch: `feature/member-2-ml-model`.
- The repository had pre-existing staged and unstaged changes, including changes to the ML, scoring, API, docs, and frontend. Those changes were preserved.
- Inspected `src/bugsim/sbert_similarity.py`, `tests/bugsim/test_sbert_similarity.py`, `src/ml/features.py`, `src/ml/profiles.py`, `src/scoring/engine.py`, `src/ml/recommender.py`, `src/ml/model.py`, and `src/app/pipeline.py`.
- The existing trainer splits by bug creation time. Its training blocks and held-out evaluation now use only resolutions known strictly before the corresponding block/test boundary; the TF-IDF vocabulary is also fit only on eligible history.

## SBERT implementation

- Uses `sentence-transformers/all-MiniLM-L6-v2`, lazily loaded as a module singleton on CPU.
- Returns float32 embeddings with 384 dimensions and L2-normalizes them. Empty text and missing values are supported; invalid containers, elements, or batch sizes fail with clear errors.
- Builds a disk-cached embedding index from resolved, assigned bugs and reuses the model and in-process index.
- Resolves a complete Hugging Face model snapshot locally before attempting the model ID, avoiding Hub metadata requests when the model is already cached.
- Ranks historical bugs by cosine similarity, with optional component/product boosts and self-match exclusion.
- A supplied evaluation cutoff now filters strictly to earlier resolution events, falling back to creation timestamps. Invalid cutoffs raise an error rather than silently disabling the temporal filter. If timestamps are unavailable, no rows pass a requested cutoff.
- Developer profiles now support an as-of timestamp. Training blocks use only earlier known resolutions; held-out profiles and similarity retrieval use only resolutions before the first test timestamp.
- Historical assignment timestamps are absent from the normalized schema, so evaluation workload uses the existing neutral unknown value instead of reconstruction from final snapshots.
- Added an offline comparison runner for Model A (TF-IDF + LinearSVC), Model B (SBERT cosine), and Model C (SBERT + expertise/recency/workload). Model A is retrained at each test timestamp to avoid using later training resolutions for earlier test bugs.
- Added `sentence-transformers` to `requirements.txt`.

## Verification

- Existing `.venv` uses Python 3.12.13. It contains `sentence-transformers` 6.3.0 and CPU-only PyTorch 2.15.0+cpu.
- The `all-MiniLM-L6-v2` model was present in the local Hugging Face cache. The unit tests loaded it successfully; tests also verified the model reports a CPU device, outputs 384-dimensional embeddings, and normalizes embeddings.
- SBERT tests: **53 passed** in 85.24 seconds.
- Maintained project suite after Phase 2 (`python -m pytest -q tests ...`): **138 passed** in 23.35 seconds, including chronological model, API, scoring, and comparison tests.
- Real-model smoke check: generated two developer profiles from resolved history, embedded a new bug with the cached CPU SBERT model, scored both profiles, and produced ranked hybrid recommendations.
- A repository-root `python -m pytest -q` attempt did not reach normal execution: collection found unmaintained root probe scripts that require running local API/Vite servers and an access-denied `pytest_cache_run` directory. Those scripts are separate from the maintained `tests/` suite. No app server was started for them.
- Pytest's repository-configured `.pytest_tmp` directory returned Windows access-denied errors on the first run. The successful run used a fresh `.sbert_pytest_tmp` base directory and disabled the pytest cache plugin. It emitted one harmless config warning because `cache_dir` is normally registered by that disabled plugin.
- The first run also identified and fixed a test assertion that converted a one-element NumPy array directly to `float`.

## Files created or modified for this work

- Modified `src/bugsim/sbert_similarity.py` for input validation, normalized cosine calculation, robust timestamp filtering, and safe missing fields.
- Modified `tests/bugsim/test_sbert_similarity.py` to cover CPU compatibility, missing/invalid input, empty input, cosine behavior, and cutoff validation; fixed the one-element-array assertion.
- Modified `src/ml/profiles.py` and `src/ml/model.py` to build training and evaluation history strictly as of chronological boundaries.
- Modified `src/ml/profiles.py` to build unit-normalized semantic developer centroids from resolved history, with a configurable minimum history threshold and safe profile cutoff metadata.
- Modified `src/ml/recommender.py`, `src/scoring/engine.py`, `src/scoring/confidence.py`, and `src/scoring/config.py` to add query-to-profile cosine scores and configurable hybrid scoring while retaining the legacy branch for bundles without semantic profiles.
- Modified `src/app/explain.py` and `docs/member3/scoring_documentation.md` to explain the semantic evidence and document experimental weights.
- Modified `tests/ml/test_features.py`, `tests/ml/test_model_and_recommender.py`, and `tests/scoring/test_scoring.py` for profiles, ranking, weights, cold-start, and temporal safety.
- Created `src/ml/sbert_experiments.py` and `tests/ml/test_sbert_experiments.py` for chronological Model A/B/C evaluation and metric reporting.
- Created `docs/member2/sbert_comparison.md` with the measured comparison results.
- Modified `requirements.txt` to include `sentence-transformers`.
- Created this report.

## Measured model comparison

The current `data/processed/bugs.parquet` contains 2,500 bugs. The chronological split used 2,000 training bugs and 374 resolved/assigned test bugs; 1,458 resolved bugs were eligible before the test boundary (`2024-10-20T05:45:00Z`). The dataset metadata label is `UNKNOWN`, so these results are specific to the current processed file and are not identified as real-world or synthetic.

| Model | Precision@1 | Precision@5 | Recall@5 | MRR | NDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A: TF-IDF + LinearSVC | 0.1872 | 0.1257 | 0.6283 | 0.3841 | 0.4082 |
| B: SBERT cosine | 0.0989 | 0.1011 | 0.5053 | 0.2859 | 0.2937 |
| C: SBERT + expertise + recency + workload | 0.1711 | 0.1246 | 0.6230 | 0.3680 | 0.3955 |

Historical workload is unavailable at test time because the normalized data has no assignment timestamp; Model C therefore uses the configured neutral unknown-workload factor. The measured results do not show SBERT outperforming Model A on this dataset.

## Integration status and remaining work

SBERT is now integrated into the recommender for model bundles that contain semantic profiles. Newly trained bundles build those profiles from resolved bugs; the recommender compares one query embedding to developer centroids. `final_rank` applies the configured hybrid formula, while the existing `components` keys and API response shape remain intact. The TF-IDF feature model is retained as the existing `relevance_score` signal and the legacy ranking branch is unchanged.

The current local trained artifact predates semantic profiles. Rebuild it with the existing training command before the live API switches to hybrid scoring. Older model bundles without semantic profile metadata continue using legacy scoring. Queries earlier than the bundle's semantic cutoff also disable semantic scoring, preventing future profile events from being used.

The initial hybrid weights are experimental and are not claimed to be optimal. On the measured dataset, Model C remains below TF-IDF + LinearSVC on the reported ranking metrics.

No model-comparison metrics or recommendation improvements are claimed in this report.
