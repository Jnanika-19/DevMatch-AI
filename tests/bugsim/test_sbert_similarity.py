"""Unit tests for src/bugsim/sbert_similarity.py

These tests are intentionally self-contained – they do NOT load the full
historical corpus or require the model to be downloaded.  Where SBERT model
inference is exercised the test uses small synthetic texts so runtime stays
under 60 s even on a slow CPU.

Run from the project root::

    python -m pytest tests/bugsim/test_sbert_similarity.py -v
"""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Import the module under test
# ---------------------------------------------------------------------------
from src.bugsim.sbert_similarity import (
    EMBEDDING_DIM,
    MODEL_NAME,
    clear_index_cache,
    cosine_similarity_matrix,
    embed_bug,
    embed_texts,
    find_similar_sbert,
    get_model,
    build_sbert_index,
    _bug_text,
)


# ===========================================================================
# 1.  Text helper
# ===========================================================================

class TestBugText:
    def test_all_fields(self):
        text = _bug_text("Crash on login", "App freezes", "auth")
        assert "Crash on login" in text
        assert "App freezes" in text
        assert "auth" in text

    def test_empty_component_omitted(self):
        text = _bug_text("T", "D", "")
        assert "Component:" not in text

    def test_all_empty_gives_space(self):
        text = _bug_text("", "", "")
        assert len(text) >= 1   # single space fallback

    def test_whitespace_stripped(self):
        text = _bug_text("  Bug  ", "  Desc  ", "  comp  ")
        assert text.startswith("Bug")

    def test_none_fields_safe(self):
        # Should not raise
        text = _bug_text(None, None, None)   # type: ignore[arg-type]
        assert isinstance(text, str)


# ===========================================================================
# 2.  Model singleton
# ===========================================================================

class TestGetModel:
    def test_model_loads_once(self):
        """Calling get_model twice returns the same object."""
        m1 = get_model()
        m2 = get_model()
        assert m1 is m2

    def test_model_is_sbert(self):
        """The loaded object should expose an encode() method."""
        model = get_model()
        assert hasattr(model, "encode"), "Model has no encode() method"

    def test_model_runs_on_cpu(self):
        assert str(get_model().device).startswith("cpu")


# ===========================================================================
# 3.  embed_texts
# ===========================================================================

class TestEmbedTexts:
    def test_output_shape(self):
        texts = ["crash on startup", "null pointer dereference"]
        vecs = embed_texts(texts)
        assert vecs.shape == (2, EMBEDDING_DIM), (
            f"Expected (2, {EMBEDDING_DIM}), got {vecs.shape}"
        )

    def test_dtype_float32(self):
        vecs = embed_texts(["test"])
        assert vecs.dtype == np.float32

    def test_unit_norm(self):
        """Every row should have L2 norm ≈ 1 (normalised embeddings)."""
        vecs = embed_texts(["crash on login", "null reference in parser"])
        norms = np.linalg.norm(vecs, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5,
                                   err_msg="Embeddings are not unit-normalised")

    def test_empty_string_handled(self):
        """Empty strings should not raise; they fall back to a single space."""
        vecs = embed_texts(["", "   "])
        assert vecs.shape == (2, EMBEDDING_DIM)

    def test_single_text(self):
        vecs = embed_texts(["single input text"])
        assert vecs.shape == (1, EMBEDDING_DIM)

    def test_batch_consistency(self):
        """The same text should produce the same embedding regardless of
        whether it is encoded alone or as part of a batch."""
        text = "toolbar resets after workspace switch"
        single = embed_texts([text])[0]
        batch  = embed_texts([text, "unrelated bug"])[0]
        np.testing.assert_allclose(single, batch, atol=1e-5)

    def test_none_text_is_treated_as_missing(self):
        vecs = embed_texts([None, "description present"])
        assert vecs.shape == (2, EMBEDDING_DIM)

    def test_empty_sequence_returns_empty_matrix(self):
        vecs = embed_texts([])
        assert vecs.shape == (0, EMBEDDING_DIM)
        assert vecs.dtype == np.float32

    @pytest.mark.parametrize("value", [None, "not a sequence", 42])
    def test_invalid_text_container_raises(self, value):
        with pytest.raises(TypeError, match="sequence"):
            embed_texts(value)  # type: ignore[arg-type]

    def test_invalid_element_raises(self):
        with pytest.raises(TypeError, match="each text"):
            embed_texts(["valid", 42])  # type: ignore[list-item]

    def test_invalid_batch_size_raises(self):
        with pytest.raises(ValueError, match="batch_size"):
            embed_texts(["valid"], batch_size=0)


# ===========================================================================
# 4.  embed_bug
# ===========================================================================

class TestEmbedBug:
    def test_output_shape(self):
        vec = embed_bug("Application crash", "Crash on startup", "ui")
        assert vec.shape == (EMBEDDING_DIM,), f"Got {vec.shape}"

    def test_unit_norm(self):
        vec = embed_bug("Bug title", "Bug description")
        norm = float(np.linalg.norm(vec))
        assert abs(norm - 1.0) < 1e-5, f"Norm = {norm}"

    def test_dtype_float32(self):
        vec = embed_bug("T", "D")
        assert vec.dtype == np.float32

    def test_empty_inputs(self):
        vec = embed_bug("", "")
        assert vec.shape == (EMBEDDING_DIM,)

    def test_missing_description_is_supported(self):
        vec = embed_bug("Title only", None)  # type: ignore[arg-type]
        assert vec.shape == (EMBEDDING_DIM,)

    def test_none_inputs_safe(self):
        # Should not raise
        vec = embed_bug(None, None)   # type: ignore[arg-type]
        assert vec.shape == (EMBEDDING_DIM,)


# ===========================================================================
# 5.  cosine_similarity_matrix
# ===========================================================================

class TestCosineSimilarityMatrix:
    def _random_unit(self, n: int) -> np.ndarray:
        rng = np.random.default_rng(42)
        x = rng.standard_normal((n, EMBEDDING_DIM)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        return x

    def test_shape(self):
        corpus = self._random_unit(10)
        query  = corpus[0]
        scores = cosine_similarity_matrix(query, corpus)
        assert scores.shape == (10,)

    def test_self_similarity_is_one(self):
        corpus = self._random_unit(5)
        for i in range(5):
            scores = cosine_similarity_matrix(corpus[i], corpus)
            assert abs(scores[i] - 1.0) < 1e-5, (
                f"Self-similarity at {i} = {scores[i]}"
            )

    def test_symmetry(self):
        """cosine(a, b) == cosine(b, a)."""
        corpus = self._random_unit(2)
        s_ab = cosine_similarity_matrix(corpus[0], corpus[1:])
        s_ba = cosine_similarity_matrix(corpus[1], corpus[:1])
        assert abs(float(s_ab[0]) - float(s_ba[0])) < 1e-5

    def test_known_values(self):
        """Identical unit vectors → 1.0; orthogonal → 0.0."""
        a = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        a[0] = 1.0
        b = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        b[1] = 1.0

        corpus = np.stack([a, b])          # shape (2, 384)
        scores = cosine_similarity_matrix(a, corpus)
        assert abs(scores[0] - 1.0) < 1e-5, "Identical vector: expected 1.0"
        assert abs(scores[1] - 0.0) < 1e-5, "Orthogonal vector: expected 0.0"

    def test_wrong_query_dim_raises(self):
        corpus = self._random_unit(3)
        bad_query = np.ones(100, dtype=np.float32)
        with pytest.raises(ValueError, match="dimensions"):
            cosine_similarity_matrix(bad_query, corpus)

    def test_wrong_corpus_shape_raises(self):
        query = self._random_unit(1)[0]
        bad_corpus = np.ones((5, 100), dtype=np.float32)
        with pytest.raises(ValueError):
            cosine_similarity_matrix(query, bad_corpus)

    def test_unnormalized_vectors_still_return_cosine(self):
        query = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        other = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        query[0], other[0] = 5.0, 2.0
        np.testing.assert_allclose(
            cosine_similarity_matrix(query, other.reshape(1, -1)), [1.0], atol=1e-6
        )

    def test_zero_vector_raises(self):
        query = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        corpus = np.ones((1, EMBEDDING_DIM), dtype=np.float32)
        with pytest.raises(ValueError, match="zero-length"):
            cosine_similarity_matrix(query, corpus)

    def test_scores_in_valid_range(self):
        corpus = self._random_unit(20)
        query  = corpus[0]
        scores = cosine_similarity_matrix(query, corpus)
        assert scores.min() >= -1.0 - 1e-5
        assert scores.max() <=  1.0 + 1e-5


# ===========================================================================
# 6.  Semantic ordering
# ===========================================================================

class TestSemanticOrdering:
    """Verify that semantically related texts score higher than unrelated ones."""

    def test_similar_bugs_score_higher_than_unrelated(self):
        """The embedding of a UI crash should be more similar to another UI
        crash than to a network timeout issue."""
        query    = embed_bug("Application toolbar crashes", "UI toolbar freezes on click")
        similar  = embed_texts(["Toolbar widget crashes when clicking button"])[0]
        unrelated = embed_texts(["Database connection timeout during query execution"])[0]

        sim_similar   = float(cosine_similarity_matrix(query, similar.reshape(1, -1))[0])
        sim_unrelated = float(cosine_similarity_matrix(query, unrelated.reshape(1, -1))[0])

        assert sim_similar > sim_unrelated, (
            f"Similar ({sim_similar:.4f}) should exceed unrelated ({sim_unrelated:.4f})"
        )

    def test_embedding_captures_domain(self):
        """Networking bugs should cluster together away from UI bugs."""
        ui_text = ["Button click does not register", "Toolbar layout resets"]
        net_text = ["TCP connection refused", "HTTP timeout on API call"]

        ui_emb  = embed_texts(ui_text)
        net_emb = embed_texts(net_text)

        intra_ui  = float(cosine_similarity_matrix(ui_emb[0], ui_emb[1:])[0])
        cross_sim = float(cosine_similarity_matrix(ui_emb[0], net_emb[:1])[0])

        # UI-to-UI similarity should be >= UI-to-network similarity
        assert intra_ui >= cross_sim - 0.05, (
            f"intra_ui={intra_ui:.4f} vs cross={cross_sim:.4f}"
        )


# ===========================================================================
# 7.  build_sbert_index (with synthetic data, no disk I/O)
# ===========================================================================

class TestBuildSbertIndex:
    """Test index building using small synthetic DataFrame and tmp_path."""

    def _make_bugs_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            "bug_id":      [1, 2, 3, 4, 5],
            "title":       ["Crash on login", "Null pointer", "Toolbar reset",
                            "Memory leak", "Login freeze"],
            "description": ["App crashes when logging in",
                            "NPE in parser module",
                            "Toolbar resets after workspace change",
                            "Memory keeps growing",
                            "UI freezes on login attempt"],
            "component":   ["auth", "parser", "ui", "memory", "auth"],
            "product":     ["platform"] * 5,
            "status":      ["RESOLVED", "RESOLVED", "CLOSED", "RESOLVED", "VERIFIED"],
            "assignee":    ["alice@ex.com", "bob@ex.com", "alice@ex.com",
                            "bob@ex.com", "charlie@ex.com"],
            "resolution":  ["FIXED"] * 5,
            "resolved_at": ["2024-01-10", "2024-02-15", "2024-03-01",
                            "2024-04-05", "2024-05-20"],
            "created_at":  ["2024-01-01", "2024-02-01", "2024-02-20",
                            "2024-03-28", "2024-05-15"],
        })

    def test_build_produces_correct_shape(self, tmp_path):
        bugs = self._make_bugs_df()
        emb_path  = tmp_path / "emb.npy"
        meta_path = tmp_path / "meta.parquet"
        embeddings, metadata = build_sbert_index(
            bugs, embeddings_path=emb_path, metadata_path=meta_path
        )
        assert embeddings.shape == (5, EMBEDDING_DIM), embeddings.shape
        assert len(metadata) == 5

    def test_build_saves_files(self, tmp_path):
        bugs = self._make_bugs_df()
        emb_path  = tmp_path / "emb.npy"
        meta_path = tmp_path / "meta.parquet"
        build_sbert_index(bugs, embeddings_path=emb_path, metadata_path=meta_path)
        assert emb_path.exists()
        assert meta_path.exists()

    def test_embeddings_are_unit_normalised(self, tmp_path):
        bugs = self._make_bugs_df()
        emb_path  = tmp_path / "emb.npy"
        meta_path = tmp_path / "meta.parquet"
        embeddings, _ = build_sbert_index(
            bugs, embeddings_path=emb_path, metadata_path=meta_path
        )
        norms = np.linalg.norm(embeddings, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_empty_resolved_raises(self, tmp_path):
        bugs = pd.DataFrame({
            "bug_id": [1], "title": ["X"], "description": ["Y"],
            "component": ["z"], "product": ["p"], "status": ["NEW"],
            "assignee": [None], "resolution": [None],
            "resolved_at": [None], "created_at": ["2024-01-01"],
        })
        with pytest.raises(ValueError, match="No resolved"):
            build_sbert_index(
                bugs,
                embeddings_path=tmp_path / "e.npy",
                metadata_path=tmp_path / "m.parquet",
            )

    def test_dtype_is_float32(self, tmp_path):
        bugs = self._make_bugs_df()
        emb_path  = tmp_path / "emb.npy"
        meta_path = tmp_path / "meta.parquet"
        embeddings, _ = build_sbert_index(
            bugs, embeddings_path=emb_path, metadata_path=meta_path
        )
        assert embeddings.dtype == np.float32


# ===========================================================================
# 8.  find_similar_sbert (mocked index to avoid disk)
# ===========================================================================

class TestFindSimilarSbert:
    """Mock the index so tests run offline without the full corpus."""

    def _make_index(self):
        """Return (embeddings, metadata) for a 5-bug synthetic corpus."""
        texts = [
            "Crash on login auth component",
            "Null pointer parser module",
            "Toolbar reset ui workspace",
            "Memory leak grows continuously",
            "Login freeze auth ui",
        ]
        embeddings = embed_texts(texts)
        metadata = pd.DataFrame({
            "bug_id":     [101, 102, 103, 104, 105],
            "title":      ["Crash on login", "Null pointer", "Toolbar reset",
                           "Memory leak", "Login freeze"],
            "assignee":   ["alice@ex.com", "bob@ex.com", "alice@ex.com",
                           "bob@ex.com", "charlie@ex.com"],
            "component":  ["auth", "parser", "ui", "memory", "auth"],
            "product":    ["platform"] * 5,
            "resolution": ["FIXED"] * 5,
            "resolved_at": ["2024-01-10", "2024-02-15", "2024-03-01",
                            "2024-04-05", "2024-05-20"],
            "created_at": ["2024-01-01", "2024-02-01", "2024-02-20",
                           "2024-03-28", "2024-05-15"],
            "status":     ["RESOLVED"] * 5,
        })
        return embeddings, metadata

    @pytest.fixture(autouse=True)
    def _patch_index(self):
        """Replace _load_or_build_index so tests never touch disk."""
        emb, meta = self._make_index()
        clear_index_cache()
        with patch(
            "src.bugsim.sbert_similarity._load_or_build_index",
            return_value=(emb, meta),
        ):
            yield
        clear_index_cache()

    # --- basic return contract -----------------------------------------------
    def test_returns_list(self):
        result = find_similar_sbert("Login crash", "App crashes on login")
        assert isinstance(result, list)

    def test_top_k_respected(self):
        result = find_similar_sbert("crash", "crash", top_k=2)
        assert len(result) <= 2

    def test_zero_top_k_returns_empty(self):
        result = find_similar_sbert("crash", "crash", top_k=0)
        assert result == []

    def test_result_keys(self):
        result = find_similar_sbert("Login crash", "App crashes on login")
        assert len(result) > 0
        required_keys = {"bug_id", "title", "similarity", "assignee",
                         "component", "resolved_at"}
        for item in result:
            assert required_keys.issubset(item.keys()), (
                f"Missing keys: {required_keys - item.keys()}"
            )

    def test_similarity_in_range(self):
        result = find_similar_sbert("Login crash", "App crashes on login", top_k=5)
        for item in result:
            assert 0.0 <= item["similarity"] <= 1.0, (
                f"Similarity {item['similarity']} out of [0, 1]"
            )

    def test_descending_order(self):
        result = find_similar_sbert("Login crash", "App crashes on login", top_k=5)
        sims = [item["similarity"] for item in result]
        assert sims == sorted(sims, reverse=True), "Results not sorted descending"

    # --- exclude_bug_id -------------------------------------------------------
    def test_exclude_bug_id_works(self):
        result = find_similar_sbert("Login crash", "App crashes on login",
                                    exclude_bug_id=101, top_k=5)
        ids = [item["bug_id"] for item in result]
        assert 101 not in ids, f"Bug 101 should have been excluded; got {ids}"

    # --- cutoff (temporal leakage prevention) ---------------------------------
    def test_cutoff_filters_future_bugs(self):
        """When cutoff is 2024-02-01, only bugs resolved before that date pass."""
        result = find_similar_sbert(
            "Memory issue", "Memory grows without bound",
            cutoff_dt="2024-02-01T00:00:00+00:00",
            top_k=5,
        )
        # Only bug 101 (resolved_at 2024-01-10) is strictly before 2024-02-01
        for item in result:
            assert item["resolved_at"] < "2024-02-01", (
                f"Bug {item['bug_id']} resolved_at={item['resolved_at']} "
                "should not appear after cutoff 2024-02-01"
            )

    def test_invalid_cutoff_raises_instead_of_disabling_filter(self):
        with pytest.raises(ValueError, match="Invalid cutoff_dt"):
            find_similar_sbert("query", "text", cutoff_dt="not-a-date")

    # --- relevance ordering ---------------------------------------------------
    def test_login_bug_ranks_auth_bugs_highly(self):
        """A login-related query should rank auth-component bugs near the top."""
        result = find_similar_sbert(
            "Application freezes on login",
            "Users cannot log in; application hangs on credential validation",
            component="auth",
            top_k=5,
        )
        assert len(result) > 0
        top_components = [item["component"] for item in result[:2]]
        assert "auth" in top_components, (
            f"Expected 'auth' in top-2 components; got {top_components}"
        )
