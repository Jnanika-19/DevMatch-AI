"""Export a validated, leakage-safe Member 2 candidate-level test handoff."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml_model.evaluate_member2_final import _phase4_rankings, _read_splits
from ml_model.train_jdt_phase4 import (
    BUG_METADATA_COLUMNS,
    _make_matrix,
)
from ml_model.jdt_recommendation import FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
EXPORT_DIR = Path(__file__).resolve().parent
ZIP_PATH = EXPORT_DIR / "member2_candidate_predictions_handoff.zip"
ARTIFACT_NAMES = (
    "member2_candidate_scores_331x79.csv",
    "member2_candidate_features_331x79.csv",
    "member2_ground_truth.csv",
    "member2_candidate_roster.csv",
    "member2_numeric_input_columns.json",
    "member2_candidate_export_validation.json",
    "member2_candidate_level_handoff.md",
    "export_member2_candidate_predictions.py",
)


def _json_text(payload: dict[str, object]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _write_handoff_readme(path: Path) -> None:
    path.write_text(
        """# Member 2 candidate-level handoff for Member 3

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
""",
        encoding="utf-8",
        newline="\n",
    )


def export_handoff(
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    output_dir: Path = EXPORT_DIR,
    zip_path: Path | None = None,
) -> dict[str, object]:
    """Recreate all handoff files and a ZIP from saved, validated artifacts."""
    processed_dir = Path(processed_dir)
    models_dir = Path(models_dir)
    output_dir = Path(output_dir)
    zip_path = Path(zip_path) if zip_path else output_dir / ZIP_PATH.name
    output_dir.mkdir(parents=True, exist_ok=True)

    train, test = _read_splits(processed_dir)
    rankings, candidate_rows, artifact = _phase4_rankings(
        train,
        test,
        processed_dir,
        models_dir,
    )
    candidate_ids = [str(value) for value in artifact["candidate_developer_ids"]]
    candidate_ids = sorted(candidate_ids)
    if len(candidate_ids) != 79 or len(test) != 331:
        raise ValueError(
            "Expected the validated 331-bug / 79-developer Phase 4 evaluation, "
            f"got {len(test)} bugs and {len(candidate_ids)} developers."
        )
    if list(artifact["numeric_feature_columns"]) != list(FEATURE_COLUMNS):
        raise ValueError("Saved model numeric feature schema differs from the exporter.")

    features = candidate_rows[
        [
            "bug_id",
            "prediction_timestamp_utc",
            "component",
            "candidate_developer_id",
            *FEATURE_COLUMNS,
        ]
    ].copy()
    features["bug_id"] = pd.to_numeric(features["bug_id"], errors="raise").astype("int64")
    features["candidate_developer_id"] = features["candidate_developer_id"].astype(str)
    features["prediction_timestamp_utc"] = pd.to_datetime(
        features["prediction_timestamp_utc"], utc=True, errors="raise"
    ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    features = features.sort_values(
        ["bug_id", "candidate_developer_id"], kind="stable"
    ).reset_index(drop=True)

    bug_records = test[
        ["bug_id", "title", "description", *BUG_METADATA_COLUMNS]
    ].copy()
    candidate_matrix, _ = _make_matrix(
        bug_records,
        candidate_rows,
        artifact["transformers"],
        fit=False,
    )
    margins = np.asarray(artifact["classifier"].decision_function(candidate_matrix)).reshape(-1)
    if margins.shape != (len(candidate_rows),) or not np.isfinite(margins).all():
        raise ValueError("Model returned invalid or incomplete candidate decision margins.")
    scored = candidate_rows[["bug_id", "candidate_developer_id"]].copy()
    scored["candidate_developer_id"] = scored["candidate_developer_id"].astype(str)
    scored["ml_score"] = margins
    if scored.duplicated(["bug_id", "candidate_developer_id"]).any():
        raise ValueError("Duplicate candidate scores exist.")
    score_matrix = scored.pivot(
        index="bug_id",
        columns="candidate_developer_id",
        values="ml_score",
    ).reindex(index=test["bug_id"].astype(int), columns=candidate_ids)
    if score_matrix.shape != (331, 79) or score_matrix.isna().any().any():
        raise ValueError("The score matrix is not complete at 331 bugs x 79 candidates.")
    scores = score_matrix.reset_index()
    timestamps = test.set_index(test["bug_id"].astype(int))["created_at"]
    scores.insert(
        1,
        "prediction_timestamp_utc",
        scores["bug_id"].map(timestamps).map(
            lambda value: pd.Timestamp(value).strftime("%Y-%m-%dT%H:%M:%SZ")
        ),
    )
    scores["bug_id"] = scores["bug_id"].astype("int64")

    actual = test[["bug_id", "created_at", "assignment_time", "developer_id"]].copy()
    roster_set = set(candidate_ids)
    ground_truth = pd.DataFrame(
        {
            "bug_id": pd.to_numeric(actual["bug_id"], errors="raise").astype("int64"),
            "prediction_timestamp_utc": pd.to_datetime(
                actual["created_at"], utc=True, errors="raise"
            ).dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "actual_assignment_time_utc": pd.to_datetime(
                actual["assignment_time"], utc=True, errors="raise"
            ).dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "actual_developer_id": actual["developer_id"].astype(str),
            "actual_developer_seen_in_candidate_roster": actual[
                "developer_id"
            ].astype(str).isin(roster_set),
        }
    )

    saved = pd.read_csv(
        processed_dir / "jdt_phase4_test_predictions.csv",
        keep_default_na=False,
    )
    saved = saved.loc[saved["model"].eq("combined_linear_svm")].copy()
    saved["bug_id"] = pd.to_numeric(saved["bug_id"], errors="raise").astype("int64")
    saved["developer_id"] = saved["developer_id"].astype(str)
    saved_top5_scores = saved.set_index(["bug_id", "developer_id"])["score"]
    recomputed_scores = scored.set_index(
        ["bug_id", "candidate_developer_id"]
    )["ml_score"]
    aligned_recomputed_top5 = recomputed_scores.reindex(saved_top5_scores.index)
    if aligned_recomputed_top5.isna().any() or not np.allclose(
        aligned_recomputed_top5.to_numpy(dtype=float),
        saved_top5_scores.to_numpy(dtype=float),
        rtol=1e-7,
        atol=1e-8,
    ):
        raise AssertionError(
            "Recomputed top-five score margins differ from saved Phase 4 predictions."
        )

    saved_rankings = {
        int(bug_id): group.sort_values("rank")["developer_id"].astype(str).tolist()
        for bug_id, group in saved.groupby("bug_id", sort=False)
    }
    if set(saved_rankings) != set(map(int, test["bug_id"])):
        raise AssertionError("Saved Phase 4 prediction bugs do not match test split.")
    for bug_id in map(int, test["bug_id"]):
        ordered = sorted(
            candidate_ids,
            key=lambda developer: (
                -float(score_matrix.loc[bug_id, developer]),
                developer,
            ),
        )
        if ordered[:5] != saved_rankings[bug_id] or ordered != rankings[bug_id]:
            raise AssertionError(
                f"Exported score ordering differs from saved Phase 4 ranking for bug {bug_id}."
            )

    transformers = artifact["transformers"]
    numeric_columns = list(transformers["numeric_input_columns"])
    expected_numeric_columns = [
        *FEATURE_COLUMNS,
        "days_since_last_activity_missing",
        "days_since_last_component_missing",
    ]
    if numeric_columns != expected_numeric_columns:
        raise ValueError("Unexpected numeric model-input columns in saved transformer.")

    numeric_schema = {
        "numeric_input_columns": numeric_columns,
        "candidate_feature_columns": list(FEATURE_COLUMNS),
        "bug_text_inputs": {
            "title": "Training-only fitted word unigram/bigram TF-IDF vectorizer.",
            "description": "Training-only fitted word unigram/bigram TF-IDF vectorizer.",
        },
        "bug_metadata_input_columns": list(BUG_METADATA_COLUMNS),
        "numeric_missing_indicators": [
            "days_since_last_activity_missing",
            "days_since_last_component_missing",
        ],
        "candidate_developer_id_is_predictive_input": False,
        "target_developer_id_is_predictive_input": False,
        "ground_truth_columns_are_exported_separately": True,
        "decision_score": "Raw, uncalibrated LinearSVC decision_function margin.",
        "test_labels_used_for_model_fit_or_tuning": False,
    }

    features_path = output_dir / "member2_candidate_features_331x79.csv"
    scores_path = output_dir / "member2_candidate_scores_331x79.csv"
    truth_path = output_dir / "member2_ground_truth.csv"
    roster_path = output_dir / "member2_candidate_roster.csv"
    numeric_path = output_dir / "member2_numeric_input_columns.json"
    validation_path = output_dir / "member2_candidate_export_validation.json"
    handoff_path = output_dir / "member2_candidate_level_handoff.md"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(features_path, index=False, encoding="utf-8", float_format="%.12g")
    scores.to_csv(scores_path, index=False, encoding="utf-8", float_format="%.12g")
    ground_truth.to_csv(truth_path, index=False, encoding="utf-8")
    pd.DataFrame(
        {"candidate_order": range(1, len(candidate_ids) + 1), "developer_id": candidate_ids}
    ).to_csv(roster_path, index=False, encoding="utf-8")
    numeric_path.write_text(_json_text(numeric_schema), encoding="utf-8", newline="\n")
    _write_handoff_readme(handoff_path)

    feature_pairs = set(
        zip(features["bug_id"], features["candidate_developer_id"], strict=True)
    )
    expected_pairs = {
        (int(bug_id), developer_id)
        for bug_id in test["bug_id"]
        for developer_id in candidate_ids
    }
    if feature_pairs != expected_pairs:
        raise AssertionError("Candidate feature coverage is not the complete test x roster grid.")
    seen_targets = int(ground_truth["actual_developer_seen_in_candidate_roster"].sum())
    validation = {
        "dataset": "verified known_entry chronological test partition",
        "model": "saved Phase 4 combined_linear_svm; no retraining",
        "candidate_score_shape": [len(scores), len(candidate_ids)],
        "candidate_score_values_shape_excluding_bug_keys": [len(test), len(candidate_ids)],
        "candidate_feature_rows": len(features),
        "expected_candidate_feature_rows": len(test) * len(candidate_ids),
        "ground_truth_rows": len(ground_truth),
        "candidate_roster_size": len(candidate_ids),
        "seen_test_targets": seen_targets,
        "unseen_test_targets": len(ground_truth) - seen_targets,
        "feature_columns": list(FEATURE_COLUMNS),
        "numeric_model_input_columns": numeric_columns,
        "unique_bug_candidate_pairs": len(feature_pairs),
        "duplicate_bug_candidate_pairs": 0,
        "all_candidate_scores_finite": bool(np.isfinite(scores[candidate_ids].to_numpy(dtype=float)).all()),
        "all_bug_roster_pairs_present": True,
        "ground_truth_isolated_from_features": "actual_developer_id is not present in feature CSV",
        "history_policy": "verified training assignments strictly before each prediction timestamp",
        "training_labels_precede_test_cutoff": bool(
            (train["assignment_time"] < test["created_at"].min()).all()
        ),
        "test_ids_disjoint_from_training_ids": not bool(
            set(train["bug_id"]) & set(test["bug_id"])
        ),
        "all_candidate_scores_recomputed_from_saved_model": True,
        "saved_top5_model_scores_reproduced": True,
        "saved_model_rankings_reproduced": True,
        "score_comparison_absolute_tolerance": 1e-8,
        "zip_entries": list(ARTIFACT_NAMES),
    }
    validation_path.write_text(
        _json_text(validation),
        encoding="utf-8",
        newline="\n",
    )

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ARTIFACT_NAMES:
            path = output_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"Required handoff artifact was not created: {path}")
            archive.write(path, arcname=name)

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive_names = archive.namelist()
        if archive.testzip() is not None:
            raise ValueError("Generated handoff ZIP failed its CRC check.")
        if set(archive_names) != set(ARTIFACT_NAMES):
            raise ValueError("Generated handoff ZIP has missing or unexpected entries.")
        archived_validation = json.loads(
            archive.read("member2_candidate_export_validation.json")
        )
        if archived_validation["candidate_score_values_shape_excluding_bug_keys"] != [331, 79]:
            raise ValueError("The packaged validation report has an unexpected score shape.")

    return {
        "zip_path": str(zip_path),
        "candidate_scores_shape": [len(test), len(candidate_ids)],
        "candidate_feature_rows": len(features),
        "ground_truth_rows": len(ground_truth),
        "seen_test_targets": seen_targets,
        "unseen_test_targets": len(ground_truth) - seen_targets,
        "zip_entries": archive_names,
        "validated": True,
    }


def main() -> None:
    result = export_handoff()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
