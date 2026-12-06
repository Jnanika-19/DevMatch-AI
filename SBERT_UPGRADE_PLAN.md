# SBERT Upgrade Plan: Explainable and Recency-Aware Intelligent Bug Assignment System (BugWise)

**Author:** Senior AI/ML Engineer & System Architect  
**Date:** 2026-11-23  
**Status:** Architecture Audit & Upgrade Roadmap  

---

## 1. Existing System Architecture Audit

The BugWise repository is an academic major project designed to automate software bug developer assignment using multi-criteria ranking and dynamic natural-language explanations.

### 1.1 Current Architecture & Components
- **Bug Representation & Similarity (`src/bugsim/`):**
  - Text normalization: HTML tag stripping, stack trace filtering, lowercasing (`src/bugsim/preprocess.py`).
  - Similarity retrieval: Scikit-learn `TfidfVectorizer` (unigrams + bigrams, sublinear TF) saved at `data/processed/tfidf.joblib`.
  - Calculates cosine similarity against historically resolved bugs stored in `data/processed/bugs.parquet`.
- **Machine Learning Relevance (`src/ml/`):**
  - Developer profiles: `dev_profiles.joblib` built from historical fix counts across components and products.
  - Pairwise feature extraction: 10 features (`tfidf_sim`, `component_resolved_count`, `product_resolved_count`, `component_match`, `product_match`, `similar_bug_hits`, `similar_bug_max_sim`, `severity_encoded`, `priority_encoded`, `days_since_last`).
  - Model: 100/300-tree `RandomForestClassifier` predicting pairwise assignment probabilities (`ml_model.joblib`).
- **Scoring Engine (`src/scoring/`):**
  - Four research gaps implemented:
    - **Gap 1 (Time-Decayed Expertise):** Exponential decay $\exp(-\Delta t / 180)$ on historical fixes.
    - **Gap 2 (Workload Awareness):** Hyperbolic capacity factor $\frac{1}{1 + \text{open\_bugs} / 10}$; neutral $0.80$ for unknown.
    - **Gap 3 (Cold-Start Handling):** Hierarchical fallbacks (code ownership, component profile, description similarity) for unseen developers.
    - **Gap 4 (Explainability):** Evidence extraction and dynamic string synthesis based on feature values.
- **Backend & Database (`src/app/`):**
  - Framework: FastAPI + Uvicorn (`src/app/main.py`).
  - Database: SQLite at `data/bugwise.db` (2,512 bugs, 12 active developers, 60 saved recommendations).
  - Routes: `GET /api/health`, `POST /api/bugs`, `GET /api/bugs`, `GET /api/bugs/{id}`, `GET /api/developers`, `GET /api/developers/{id}`, `GET /api/dashboard`.
- **Frontend (`frontend/`):**
  - Framework: React 18 + Vite (`frontend/src/App.jsx`).
  - Views: Assignment Dashboard, New Bug Submission, Bug History, Bug Detail with Explainability, Developer Directory, Developer Profile, Demo Authentication (Login / Sign Up).
- **Dataset Ground Truth:**
  - Eclipse JDT dataset: `jdt_known_entry_train.csv` (1,298 bugs, 79 developer classes) and `jdt_known_entry_test.csv` (331 bugs, 60 developer classes).
  - Chronological split without future data leakage.

---

## 2. Existing Working Modules vs. Missing Functionality

| Module | Current Implementation | SBERT Upgrade Requirement | Status |
|---|---|---|---|
| **Text Embedding** | TF-IDF sparse vectors (max 30,000 features) | SBERT `sentence-transformers/all-MiniLM-L6-v2` dense 384-d embeddings | ❌ Not Implemented |
| **Model Inference** | Scikit-learn CPU vectorizer | PyTorch + Sentence-Transformers CPU singleton inference | ❌ Dependencies Missing |
| **Bug Similarity** | TF-IDF Cosine Similarity | Dense SBERT Embedding Cosine Similarity with precomputed cache | ❌ Not Implemented |
| **Developer Expertise** | Raw & time-decayed bug fix counts | Semantic Developer Profiles (mean SBERT vectors of resolved bugs) | ❌ Not Implemented |
| **Scoring Formula** | $0.40 \text{ Exp} + 0.20 \text{ Sim} + 0.20 \text{ Rec} + 0.20 \text{ Work}$ | $0.50 \text{ SBERT Sim} + 0.25 \text{ Expertise} + 0.15 \text{ Recency} + 0.10 \text{ Workload}$ | ❌ Needs Update |
| **Evaluation Suite** | Evaluated TF-IDF + LinearSVC, LogReg, RF | 3-way evaluation: Model A (LinearSVC), Model B (SBERT), Model C (Hybrid) | ❌ Needs SBERT run |
| **API Endpoints** | `/api/bugs`, `/api/developers`, `/api/dashboard` | Add `/api/bugs/recommend`, `/api/model/metrics`, `/api/model/status` | ⚠️ Partially Present |
| **Frontend Dashboard** | Displays TF-IDF similarity & signals | Add SBERT score breakdown, model metrics comparison tab | ⚠️ Working; needs SBERT view |

---

## 3. Proposed SBERT Architecture

```mermaid
flowchart TD
    subgraph Input ["Incoming Bug Report"]
        B1["Title + Description + Component"]
    end

    subgraph SBERT ["SBERT Semantic Layer (all-MiniLM-L6-v2)"]
        M1["SentenceTransformer('all-MiniLM-L6-v2') (384-dim, normalized)"]
        E1["Query Dense Embedding (1 x 384)"]
        CACHE[("Precomputed Historical Embeddings (N x 384)")]
    end

    subgraph Matching ["Semantic Similarity & Developer Profiles"]
        SIM["Bug-to-Bug Cosine Similarity\n(Retrieve Top Similar Historical Bugs)"]
        DEV_PROF[("Developer Semantic Profiles\n(Mean SBERT Vectors per Developer)")]
        DEV_SIM["Bug-to-Developer Semantic Match Score"]
    end

    subgraph Scoring ["Multi-Criteria Scoring Engine"]
        F1["0.50 x Semantic Similarity"]
        F2["0.25 x Developer Expertise (Domain / Fixes)"]
        F3["0.15 x Recency Score (exp(-lambda * days))"]
        F4["0.10 x Workload Score (1 / (1 + load/cap))"]
        FINAL["Hybrid Score = F1 + F2 + F3 + F4 (0.0 to 1.0)"]
    end

    subgraph Explain ["Explainable AI Output"]
        RANK["Top-5 Ranked Developers"]
        REASON["Score Breakdown + Citing Similar Historical Bugs"]
    end

    B1 --> M1 --> E1
    E1 --> SIM
    CACHE --> SIM
    E1 --> DEV_SIM
    DEV_PROF --> DEV_SIM

    SIM --> F1
    DEV_SIM --> F2
    FINAL --> RANK
    F1 & F2 & F3 & F4 --> FINAL
    RANK --> REASON
```

---

## 4. Implementation Steps & File Modifications

### Phase 1: Environment & Dependency Setup
- Add `sentence-transformers` and `torch` (CPU wheel) to project virtual environment and `requirements.txt`.
- Verify CPU inference compatibility.

### Phase 2: SBERT Embedding & Storage Module (`src/bugsim/sbert_similarity.py`)
- **New file:** `src/bugsim/sbert_similarity.py`
  - Singleton model manager for `sentence-transformers/all-MiniLM-L6-v2`.
  - Input text formulation: `f"{title}. {description}. Component: {component}"`.
  - Batch generation and caching to `data/processed/sbert_embeddings.npy` and `data/processed/sbert_metadata.parquet`.
  - Cosine similarity computation with support for excluding query bug ID and filtering resolved bugs.
- **Preserved:** Keep `src/bugsim/similarity.py` (TF-IDF) intact for Model A baseline comparison.

### Phase 3: Developer Semantic Profiles (`src/ml/sbert_profiles.py`)
- **New file:** `src/ml/sbert_profiles.py`
  - Compute developer semantic profile vectors by aggregating SBERT embeddings of bugs resolved chronologically before test split.
  - Store profiles in `data/processed/sbert_developer_profiles.joblib`.
  - Prevent temporal data leakage.

### Phase 4: Hybrid Recommendation Engine (`src/scoring/hybrid_recommender.py`)
- **New file:** `src/scoring/hybrid_recommender.py`
  - Implements the exact scoring formula:
    $$\text{Final Score}(d) = 0.50 \times \text{Sim} + 0.25 \times \text{Expertise} + 0.15 \times \text{Recency} + 0.10 \times \text{Workload}$$
  - Full cold-start handling for developers with zero history.
  - Generates transparent score breakdown: `semantic_similarity`, `expertise_score`, `recency_score`, `workload_score`, `final_score`.

### Phase 5: Dynamic Explainability (`src/app/sbert_explain.py`)
- Enhance dynamic explanation generation to cite actual SBERT similarity metrics and specific historical bug IDs resolved by the developer.

### Phase 6: API Integration (`src/app/main.py`)
- Integrate SBERT hybrid recommender into `POST /api/bugs`.
- Add endpoints:
  - `POST /api/bugs/recommend`
  - `GET /api/bugs/{id}/similar`
  - `GET /api/developers/{id}/expertise`
  - `GET /api/model/metrics`
  - `GET /api/model/status`
- Retain all existing API contracts for backward compatibility.

### Phase 7: Model Evaluation (Model A vs Model B vs Model C)
- Script: `scripts/evaluate_sbert_comparison.py`
  - Evaluate on chronological Eclipse JDT test split (1,298 train / 331 test bugs).
  - Model A: TF-IDF + LinearSVC baseline.
  - Model B: SBERT + Cosine Similarity.
  - Model C: SBERT + Hybrid (Expertise + Recency + Workload).
  - Metrics: Precision@1, Precision@5, Recall@5, MRR, NDCG@5, Top-1 Accuracy.
  - Export comparison table to `docs/sbert_model_comparison.md` and CSV.

### Phase 8: Frontend Dashboard Improvements
- Upgrade `frontend/src/App.jsx` to display:
  - SBERT semantic similarity score pill.
  - 5-signal breakdown (Semantic Similarity, Expertise, Recency, Workload, Final Score).
  - Model Performance tab comparing Model A, Model B, Model C.
  - Preserve all existing styles, demo auth, and navigation.

---

## 5. Backward Compatibility Strategy

1. **Do Not Overwrite Existing Models:**
   - Existing TF-IDF index (`data/processed/tfidf.joblib`) and ML bundle (`data/processed/ml_model.joblib`) remain untouched.
   - SBERT embeddings and profiles will be saved in separate files (`sbert_embeddings.npy`, `sbert_developer_profiles.joblib`).
2. **Preserve Existing API Endpoints:**
   - `POST /api/bugs`, `GET /api/bugs`, `GET /api/developers`, `GET /api/dashboard` remain fully functional and return compatible JSON schemas.
3. **Preserve Frontend:**
   - Existing routes and components continue to work; SBERT features are seamlessly layered on top.

---

## 6. Testing Strategy

1. **Unit Tests:**
   - Test SBERT model loading (singleton pattern).
   - Test embedding dimensionality (384) and L2 normalization.
   - Test cosine similarity calculations.
   - Test cold-start developer handling.
2. **Integration Tests:**
   - Test Top-5 recommendation ordering and score boundaries ($[0, 1]$).
   - Test explanation synthesis with actual feature values.
   - Test API response contracts.
3. **Evaluation Verification:**
   - Validate chronological integrity (no future data leakage).
   - Verify metrics on actual 331 JDT test bugs.
