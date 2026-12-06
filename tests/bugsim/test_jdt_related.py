from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.bugsim.jdt_related import (
    EMBEDDING_DIM,
    JdtRelatedIndexStale,
    JdtRelatedIndexUnavailable,
    build_jdt_sbert_index,
    find_jdt_related_bugs,
    load_jdt_sbert_index,
)


def _history(path):
    rows = [
        ("100", "query source", "same semantic query", "JDT", "Core",
         "2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z", "known_entry"),
        ("101", "same-core candidate", "related text", "JDT", "Core",
         "2024-01-01T00:00:00Z", "2024-01-01T02:00:00Z", "known_entry"),
        ("102", "other-high candidate", "related text", "JDT", "UI",
         "2024-01-01T00:00:00Z", "2024-01-01T03:00:00Z", "known_entry"),
        ("103", "future query", "same semantic query", "JDT", "Core",
         "2024-01-01T00:00:00Z", "2024-02-01T00:00:00Z", "known_entry"),
        ("104", "provisional same-core", "related text", "JDT", "Core",
         "2024-01-01T00:00:00Z", "2024-01-01T02:00:00Z", "provisional"),
        ("105", "other product same-core", "related text", "CDT", "Core",
         "2024-01-01T00:00:00Z", "2024-01-01T02:00:00Z", "known_entry"),
        ("106", "at-cutoff same-core", "related text", "JDT", "Core",
         "2024-01-01T00:00:00Z", "2024-02-01T00:00:00Z", "known_entry"),
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "bug_id", "title", "description", "product", "component",
            "created_at", "assignment_time", "label_type",
        ],
    )
    frame.to_csv(path, index=False)
    return frame


def _fake_embedder(texts):
    embeddings = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
    for index, text in enumerate(texts):
        lowered = text.casefold()
        if "same-core" in lowered or "query source" in lowered or "future query" in lowered:
            embeddings[index, 0] = 1.0 if "query" in lowered else 0.8
            embeddings[index, 1] = 0.0 if "query" in lowered else 0.6
        elif "other-high" in lowered:
            embeddings[index, 0] = 0.82
            embeddings[index, 1] = math.sqrt(1.0 - 0.82**2)
        else:
            embeddings[index, 2] = 1.0
    return embeddings


def _query_embedder(_title, _description, _component):
    vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vector[0] = 1.0
    return vector


@pytest.fixture
def built_index(tmp_path):
    source_path = tmp_path / "jdt_history.csv"
    _history(source_path)
    cache_dir = tmp_path / "index" / "v1"
    manifest = build_jdt_sbert_index(
        source_path=source_path,
        cache_dir=cache_dir,
        text_embedder=_fake_embedder,
    )
    index = load_jdt_sbert_index(source_path=source_path, cache_dir=cache_dir)
    return source_path, cache_dir, manifest, index


def test_build_publishes_manifest_with_versioned_model_and_normalized_vectors(
    built_index,
):
    _, _, manifest, index = built_index

    assert manifest["index_version"] == 1
    assert manifest["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert manifest["embedding_dimensions"] == 384
    assert manifest["text_format"] == "title-description-component-v1"
    assert len(manifest["corpus_fingerprint"]) == 64
    assert index.embeddings.shape == (5, EMBEDDING_DIM)
    np.testing.assert_allclose(
        np.linalg.norm(index.embeddings, axis=1), 1.0, atol=1e-5
    )


def test_retrieval_filters_non_jdt_non_known_future_and_source_bug(built_index):
    _, _, _, index = built_index

    results = find_jdt_related_bugs(
        "query",
        "same semantic query",
        component="Core",
        query_timestamp="2024-02-01T00:00:00Z",
        source_bug_id=100,
        index=index,
        query_embedder=_query_embedder,
    )

    assert [row["bug_id"] for row in results] == ["101", "102"]
    assert all(
        set(row) == {
            "bug_id",
            "title",
            "description",
            "raw_cosine_similarity",
            "contextual_ranking_score",
        }
        for row in results
    )
    assert results[0]["raw_cosine_similarity"] == pytest.approx(0.8)
    assert results[0]["contextual_ranking_score"] == pytest.approx(0.85)
    assert results[1]["raw_cosine_similarity"] == pytest.approx(0.82)
    assert results[1]["contextual_ranking_score"] == pytest.approx(0.82)


def test_strict_assignment_cutoff_and_empty_results_do_not_embed(built_index):
    _, _, _, index = built_index

    results = find_jdt_related_bugs(
        "query",
        query_timestamp="2024-01-01T01:00:00Z",
        index=index,
        query_embedder=lambda *_args: pytest.fail("No eligible history should be embedded."),
    )

    assert results == []


def test_source_bug_is_included_when_no_exclusion_id_is_supplied(built_index):
    _, _, _, index = built_index

    results = find_jdt_related_bugs(
        "query",
        query_timestamp="2024-01-01T02:00:00Z",
        index=index,
        query_embedder=_query_embedder,
    )

    assert "100" in {row["bug_id"] for row in results}


def test_missing_index_fails_without_building(tmp_path):
    source_path = tmp_path / "jdt_history.csv"
    _history(source_path)

    with pytest.raises(JdtRelatedIndexUnavailable, match="has not been built"):
        load_jdt_sbert_index(
            source_path=source_path,
            cache_dir=tmp_path / "missing-index",
        )


def test_changed_corpus_marks_published_index_stale(built_index):
    source_path, cache_dir, _, _ = built_index
    history = pd.read_csv(source_path, keep_default_na=False, dtype={"bug_id": "string"})
    history.loc[len(history)] = [
        "107", "new row", "new description", "JDT", "Core",
        "2024-01-01T00:00:00Z", "2024-01-01T04:00:00Z", "known_entry",
    ]
    history.to_csv(source_path, index=False)

    with pytest.raises(JdtRelatedIndexStale, match="corpus has changed"):
        load_jdt_sbert_index(source_path=source_path, cache_dir=cache_dir)


def test_rebuild_publishes_new_generation_without_overwriting_old_one(built_index):
    source_path, cache_dir, _, old_index = built_index

    build_jdt_sbert_index(
        source_path=source_path,
        cache_dir=cache_dir,
        text_embedder=_fake_embedder,
    )
    new_index = load_jdt_sbert_index(source_path=source_path, cache_dir=cache_dir)

    assert new_index.generation != old_index.generation
    assert (cache_dir / "generations" / old_index.generation).is_dir()
    assert (cache_dir / "generations" / new_index.generation).is_dir()


def test_naive_query_timestamp_is_rejected(built_index):
    _, _, _, index = built_index

    with pytest.raises(ValueError, match="timezone"):
        find_jdt_related_bugs(
            "query",
            query_timestamp="2024-02-01",
            index=index,
            query_embedder=_query_embedder,
        )
