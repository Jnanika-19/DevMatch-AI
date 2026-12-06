import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from src.ml.features import FEATURE_NAMES, create_pair_features
from src.ml.profiles import build_profiles


def toy_history():
    return pd.DataFrame([
        {"bug_id": i, "assignee": dev, "product": "platform", "component": "ui",
         "severity": "major", "priority": "p1", "title": "login crash in ui",
         "description": "login crash when opening view", "status": "RESOLVED",
         "created_at": f"2020-01-{i:02d}T00:00:00Z", "resolved_at": f"2020-01-{i:02d}T01:00:00Z"}
        for i, dev in [(1, "dev-a@example.org"), (2, "dev-a@example.org"),
                       (3, "dev-b@example.org"), (4, "dev-b@example.org")]
    ])


def test_feature_shape_and_no_nans():
    history = toy_history()
    profiles = build_profiles(history, db_path=False)
    features = create_pair_features({"product": "platform", "component": "ui",
                                     "title": "login crash", "description": "view crash",
                                     "severity": "major", "priority": "p1"},
                                    "dev-a@example.org", profiles, [])
    assert list(features) == FEATURE_NAMES
    assert np.isfinite(np.asarray(list(features.values()))).all()


def test_profiles_exclude_resolutions_at_or_after_prediction_cutoff():
    history = toy_history()
    profiles = build_profiles(
        history, db_path=False, as_of="2020-01-04T00:00:00Z"
    )
    assert profiles["profiles"]["dev-a@example.org"]["total_resolved"] == 2
    assert profiles["profiles"]["dev-b@example.org"]["total_resolved"] == 1


def test_semantic_profiles_use_only_resolved_history_and_enforce_minimum():
    history = toy_history()

    def fake_embeddings(texts):
        result = np.zeros((len(texts), 384), dtype=np.float32)
        # Rows are ordered after the as-of filter: two for dev-a, one for dev-b.
        result[0:2, 0] = 1.0
        result[2, 1] = 1.0
        return result

    with patch("src.ml.profiles.embed_texts", side_effect=fake_embeddings):
        profiles = build_profiles(
            history, db_path=False, as_of="2020-01-04T00:00:00Z",
            include_semantic=True, semantic_min_history=2,
        )

    assert profiles["semantic_profile_counts"] == {
        "dev-a@example.org": 2, "dev-b@example.org": 1,
    }
    assert profiles["semantic_profile_as_of"] == "2020-01-04T00:00:00+00:00"
    assert set(profiles["semantic_profiles"]) == {"dev-a@example.org"}
    assert np.linalg.norm(profiles["semantic_profiles"]["dev-a@example.org"]) == pytest.approx(1.0)


def test_baseline_profile_build_does_not_load_sbert():
    with patch("src.ml.profiles.embed_texts") as embed:
        profiles = build_profiles(toy_history(), db_path=False)
    embed.assert_not_called()
    assert "semantic_profiles" not in profiles
