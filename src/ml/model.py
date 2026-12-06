"""Leakage-aware chronological training and comparison of assignment models."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from src.bugsim.similarity import SimilarityIndex
from src.ml.feature_selection import feature_names, select_features
from src.ml.features import FEATURE_NAMES, create_pair_features_batch
from src.ml.profiles import build_profiles, resolved_history_as_of, save_profiles
from src.scoring.engine import final_rank

SEED = 42
MODEL_PATH = Path("data/processed/ml_model.joblib")
RESOLVED = {"RESOLVED", "VERIFIED", "CLOSED"}


def time_split(bugs: pd.DataFrame, train_fraction: float = 0.8):
    """Sort unique bug snapshots by creation time and split chronologically."""
    data = bugs.drop_duplicates(subset="bug_id", keep="last").copy()
    data = data[data["created_at"].notna()].sort_values("created_at").reset_index(drop=True)
    if len(data) < 20:
        raise ValueError("At least 20 bugs with valid timestamps are required for evaluation")
    cutoff = int(len(data) * train_fraction)
    if cutoff < 10 or cutoff >= len(data):
        raise ValueError("Chronological split left too few train or test bugs")
    return data.iloc[:cutoff].copy(), data.iloc[cutoff:].copy()


def build_training_pairs(train_bugs: pd.DataFrame, max_negatives: int = 12):
    """Build binary developer pairs in forward-only time blocks to prevent leakage."""
    rng = random.Random(SEED)
    data = train_bugs.drop_duplicates(subset="bug_id", keep="last").sort_values("created_at").reset_index(drop=True)
    eligible = data[data["status"].astype(str).str.upper().isin(RESOLVED)
                    & data["assignee"].notna()].copy().reset_index(drop=True)
    if eligible.empty:
        raise ValueError("No resolved, assigned bugs available in the training period")
    # Each block uses only resolved history strictly earlier than that block.
    blocks = [b for b in np.array_split(np.arange(len(eligible)), min(6, max(2, len(eligible) // 30))) if len(b)]
    pair_rows, labels, group_ids = [], [], []
    for block in blocks:
        start = int(block[0])
        block_start = pd.to_datetime(eligible.iloc[start]["created_at"], utc=True)
        history = resolved_history_as_of(eligible.iloc[:start], block_start)
        if history["assignee"].nunique() < 2:
            continue
        profile_bundle = build_profiles(history, db_path=False, as_of=block_start)
        similarity = SimilarityIndex().fit(history)
        active = set(profile_bundle["developer_ids"])
        for position in block:
            row = eligible.iloc[int(position)]
            gold = str(row["assignee"])
            candidates = sorted(active | {gold})
            negatives = [candidate for candidate in candidates if candidate != gold]
            if len(negatives) > max_negatives:
                negatives = rng.sample(negatives, max_negatives)
            bug = row.to_dict()
            similar = similarity.find(bug.get("title", ""), bug.get("description", ""),
                                      bug.get("product"), bug.get("component"), 10)
            pair_features = create_pair_features_batch(bug, negatives + [gold], profile_bundle, similar)
            for developer_id, features in zip(negatives + [gold], pair_features):
                pair_rows.append(features)
                labels.append(int(developer_id == gold))
                group_ids.append(str(row["bug_id"]))
    if not pair_rows or len(set(labels)) < 2:
        raise ValueError("Not enough historical developers to form positive and negative training pairs")
    return pd.DataFrame(pair_rows, columns=FEATURE_NAMES), np.asarray(labels), np.asarray(group_ids)


def make_test_candidates(test_bugs: pd.DataFrame, train_history: pd.DataFrame):
    if test_bugs.empty:
        history = train_history[train_history["status"].astype(str).str.upper().isin(RESOLVED)
                                & train_history["assignee"].notna()].copy()
        return [], build_profiles(history, db_path=False)
    cutoff = pd.to_datetime(test_bugs["created_at"], utc=True, errors="coerce").min()
    if pd.isna(cutoff):
        raise ValueError("Test bugs require valid creation timestamps")
    history = resolved_history_as_of(train_history, cutoff)
    profile_bundle = build_profiles(history, db_path=False, as_of=cutoff)
    # Fit text vocabulary only on records resolved and known at the test boundary.
    similarity = SimilarityIndex().fit(history)
    candidates = []
    for _, row in test_bugs.iterrows():
        bug = row.to_dict()
        similar = similarity.find(bug.get("title", ""), bug.get("description", ""),
                                  bug.get("product"), bug.get("component"), 10)
        items = list(zip(profile_bundle["developer_ids"], create_pair_features_batch(
            bug, profile_bundle["developer_ids"], profile_bundle, similar)))
        candidates.append({"bug": bug, "similar": similar, "candidates": items,
                           "actual": str(bug.get("assignee") or "")})
    return candidates, profile_bundle


def ranking_metrics(actuals, rankings, ks=(1, 3, 5, 10)):
    valid = [(str(actual), list(ranking)) for actual, ranking in zip(actuals, rankings)
             if actual and actual in ranking]
    if not valid:
        return {f"precision@{k}": 0.0 for k in ks} | {f"recall@{k}": 0.0 for k in ks} | {"mrr": 0.0, "map": 0.0, "evaluated_bugs": 0}
    output = {}
    reciprocal, ap = [], []
    for k in ks:
        p_values, r_values = [], []
        for actual, ranking in valid:
            hit = actual in ranking[:k]
            p_values.append(float(hit) / min(k, len(ranking)))
            r_values.append(float(hit))
        output[f"precision@{k}"] = float(np.mean(p_values))
        output[f"recall@{k}"] = float(np.mean(r_values))
    for actual, ranking in valid:
        pos = ranking.index(actual) + 1
        reciprocal.append(1.0 / pos)
        ap.append(1.0 / pos)  # single ground-truth developer per bug
    output.update(mrr=float(np.mean(reciprocal)), map=float(np.mean(ap)), evaluated_bugs=len(valid))
    return output


def _fit_model(name, X, y, mask):
    if name == "random_forest":
        model = RandomForestClassifier(n_estimators=300, random_state=SEED,
                                       class_weight="balanced", n_jobs=-1)
    elif name == "logistic_regression":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000,
                                                                    class_weight="balanced",
                                                                    random_state=SEED))
    else:
        raise ValueError(f"Unknown model: {name}")
    model.fit(X[:, mask], y)
    return model


def _predict(model, X, mask):
    if hasattr(model, "predict_proba"):
        result = model.predict_proba(X[:, mask])
        classes = model.classes_ if hasattr(model, "classes_") else model[-1].classes_
        positive = int(np.flatnonzero(classes == 1)[0])
        return result[:, positive]
    return model.decision_function(X[:, mask])


def train_and_evaluate(bugs: pd.DataFrame, artifact_path: str | Path = MODEL_PATH,
                       report_dir: str | Path = "docs/member2") -> dict:
    random.seed(SEED)
    np.random.seed(SEED)
    train_bugs, test_bugs = time_split(bugs)
    test_bugs = test_bugs[test_bugs["status"].astype(str).str.upper().isin(RESOLVED)
                          & test_bugs["assignee"].notna()].copy()
    train_pairs, labels, groups = build_training_pairs(train_bugs)
    X_train = train_pairs.to_numpy(dtype=float)
    selection = select_features(X_train, labels, groups, seed=SEED)
    adaptive_mask = selection["indices"]
    fixed_mask = selection["fixed_top5_indices"]
    models = {}
    results = []
    evaluation_cutoff = pd.to_datetime(test_bugs["created_at"], utc=True).min()
    history = resolved_history_as_of(train_bugs, evaluation_cutoff)
    test_candidates, test_profiles = make_test_candidates(test_bugs, history)
    actuals = [entry["actual"] for entry in test_candidates]
    eligible_candidates = [entry for entry in test_candidates if entry["actual"] in {d for d, _ in entry["candidates"]}]
    actuals = [entry["actual"] for entry in eligible_candidates]
    if not eligible_candidates:
        raise ValueError("No test-period assignees occur in the training period")
    for model_name in ("random_forest", "logistic_regression"):
        train_start = time.perf_counter()
        model = _fit_model(model_name, X_train, labels, adaptive_mask)
        train_seconds = time.perf_counter() - train_start
        ranked, prediction_seconds = _rank_test(model, eligible_candidates, adaptive_mask)
        metrics = ranking_metrics(actuals, ranked)
        results.append({"model": model_name, **metrics, "training_seconds": train_seconds,
                        "prediction_seconds_per_bug": prediction_seconds / len(ranked)})
        models[model_name] = model
    # Popularity baseline uses only the training partition.
    popularity = history["assignee"].astype(str).value_counts().to_dict()
    pop_ranked = [[dev for dev, _ in sorted(entry["candidates"],
                                            key=lambda pair: (-popularity.get(pair[0], 0), pair[0]))]
                  for entry in eligible_candidates]
    results.append({"model": "popularity_baseline", **ranking_metrics(actuals, pop_ranked),
                    "training_seconds": 0.0, "prediction_seconds_per_bug": 0.0})
    # Also measure fixed top-five Random Forest as the selector comparison baseline.
    fixed_model = _fit_model("random_forest", X_train, labels, fixed_mask)
    fixed_ranked, _ = _rank_test(fixed_model, eligible_candidates, fixed_mask)
    results.append({"model": "random_forest_fixed_top5_features",
                    **ranking_metrics(actuals, fixed_ranked), "training_seconds": 0.0,
                    "prediction_seconds_per_bug": 0.0})
    workload_counts = {}
    # Historical assignment timestamps are not present in the normalized schema,
    # so a test-time workload reconstructed from final snapshots could leak later
    # assignments. Use the documented neutral unknown-workload factor instead.
    for developer in test_profiles["developer_ids"]:
        workload_counts[developer] = None
    full_ranked, component_ranked, pipeline_time = _score_full_pipeline(
        models["random_forest"], eligible_candidates, adaptive_mask, test_profiles,
        workload_counts,
    )
    results.append({"model": "full_pipeline", **ranking_metrics(actuals, full_ranked),
                    "training_seconds": 0.0,
                    "prediction_seconds_per_bug": pipeline_time / max(1, len(full_ranked))})
    results.append({"model": "component_resolved_count_baseline",
                    **ranking_metrics(actuals, component_ranked), "training_seconds": 0.0,
                    "prediction_seconds_per_bug": 0.0})
    report_path = Path(report_dir)
    report_path.mkdir(parents=True, exist_ok=True)
    results_frame = pd.DataFrame(results)
    results_frame.to_csv(report_path / "model_comparison.csv", index=False)
    _write_selection_report(selection, report_path / "feature_selection.md")
    _write_model_report(results_frame, selection, report_path / "model_comparison.md",
                        str(bugs.attrs.get("dataset_label", "UNKNOWN")))
    # Refit expertise on all history for inference, after the holdout evaluation.
    # Keep resolved-only expertise counts while preserving open-assignment workload.
    final_profiles = build_profiles(bugs, include_semantic=True)
    save_profiles(final_profiles)
    final_model = _fit_model("random_forest", X_train, labels, adaptive_mask)
    _write_feature_importance(final_model, feature_names(adaptive_mask), report_path / "feature_importance.png")
    bundle = {
        "model": final_model, "feature_mask": adaptive_mask,
        "feature_names": feature_names(adaptive_mask), "profiles": final_profiles,
        "dataset_label": str(bugs.attrs.get("dataset_label", "UNKNOWN")),
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "training_bug_count": int(len(train_bugs)), "selection": selection,
    }
    artifact_path = Path(artifact_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifact_path)
    _write_rankings(eligible_candidates, final_model, adaptive_mask, report_path / "test_rankings.csv")
    return {"comparison": results_frame, "selection": selection, "bundle": bundle,
            "train_bugs": train_bugs, "test_bugs": test_bugs,
            "evaluated_bugs": len(eligible_candidates),
            "test_candidates": eligible_candidates, "test_profiles": test_profiles,
            "full_pipeline_latency_seconds": pipeline_time}


def _rank_test(model, entries, mask):
    rankings, duration = [], 0.0
    for entry in entries:
        devs = [dev for dev, _ in entry["candidates"]]
        matrix = np.asarray([[features[name] for name in FEATURE_NAMES]
                             for _, features in entry["candidates"]], dtype=float)
        start = time.perf_counter()
        scores = _predict(model, matrix, mask)
        duration += time.perf_counter() - start
        rankings.append([devs[i] for i in np.argsort(scores)[::-1]])
    return rankings, duration


def _score_full_pipeline(model, entries, mask, profiles, workload):
    full_ranked, component_ranked = [], []
    duration = 0.0
    for entry in entries:
        developers = [developer for developer, _ in entry["candidates"]]
        matrix = np.asarray([[features[name] for name in FEATURE_NAMES]
                             for _, features in entry["candidates"]], dtype=float)
        start = time.perf_counter()
        relevance = _predict(model, matrix, mask)
        candidates = []
        for (developer, features), score in zip(entry["candidates"], relevance):
            evidence = dict(features)
            developer_profile = profiles["profiles"].get(developer, {})
            evidence["total_resolved"] = float(developer_profile.get("total_resolved", 0))
            candidates.append({"developer_id": developer, "relevance_score": float(score),
                               "feature_evidence": evidence})
        scored = final_rank(candidates, entry["bug"], entry["similar"], workload, top_k=10)
        duration += time.perf_counter() - start
        full_ranked.append([item["developer_id"] for item in scored])
        component_ranked.append([developers[i] for i in np.argsort(
            matrix[:, FEATURE_NAMES.index("component_resolved_count")])[::-1]])
    return full_ranked, component_ranked, duration


def _write_rankings(entries, model, mask, path):
    rankings, _ = _rank_test(model, entries, mask)
    rows = []
    for entry, ranking in zip(entries, rankings):
        rows.append({"bug_id": entry["bug"]["bug_id"], "actual_assignee": entry["actual"],
                     "top_5": "|".join(ranking[:5]), "correct_in_top_5": entry["actual"] in ranking[:5]})
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_feature_importance(model, names, path):
    """Save a compact feature importance plot for the fitted Random Forest."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    importance = model.feature_importances_
    order = np.argsort(importance)
    figure, axis = plt.subplots(figsize=(8, max(3, len(names) * 0.45)))
    axis.barh(np.asarray(names)[order], importance[order], color="#276678")
    axis.set_xlabel("Impurity-based importance")
    axis.set_title("BugWise Random Forest feature importance")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _write_selection_report(selection, path):
    adaptive = feature_names(selection["indices"])
    fixed = feature_names(selection["fixed_top5_indices"])
    scores = dict(zip(FEATURE_NAMES, selection["scores"]))
    text = "# Adaptive Feature Selection\n\n"
    text += "Scores combine normalized mutual information and Random Forest importance. "
    text += "A feature-score quantile is selected by GroupKFold CV over bug IDs; the quantile adapts to the examples-to-features ratio.\n\n"
    text += f"Selected quantile: `{selection['quantile']:.3f}`; CV F1: `{selection['cv_f1']}`.\n\n"
    text += "## Adaptive features\n\n" + "\n".join(f"- `{name}` — {scores[name]:.4f}" for name in adaptive)
    text += "\n\n## Fixed top-five baseline\n\n" + "\n".join(f"- `{name}` — {scores[name]:.4f}" for name in fixed)
    text += "\n\nMetrics in this report are selected using training-only folds; final comparisons are in `model_comparison.md`.\n"
    path.write_text(text, encoding="utf-8")


def _write_model_report(results, selection, path, dataset_label):
    text = f"# Model Comparison\n\nDataset label: **{dataset_label}**. This label controls interpretation: synthetic results are only pipeline demonstrations.\n\n"
    text += f"Training pair feature selection retained {len(selection['indices'])} adaptive features. Test-period rows with developers unseen in training are excluded from closed-set ranking metrics; see `model_comparison.csv` for counts.\n\n"
    metric_columns = ["precision@1", "recall@1", "precision@3", "recall@3",
                      "precision@5", "recall@5", "precision@10", "recall@10", "mrr", "map"]
    text += "| model | evaluated bugs | " + " | ".join(metric_columns) + " | training seconds | prediction seconds/bug |\n"
    text += "| --- | ---: | " + " | ".join(["---:"] * len(metric_columns)) + " | ---: | ---: |\n"
    for _, row in results.iterrows():
        values = " | ".join(f"{float(row[column]):.4f}" for column in metric_columns)
        text += (f"| {row['model']} | {int(row['evaluated_bugs'])} | {values} | "
                 f"{row['training_seconds']:.4f} | {row['prediction_seconds_per_bug']:.6f} |\n")
    text += "\nThe primary model is a 300-tree RandomForestClassifier (seed 42, balanced classes). LogisticRegression and a training-period popularity ranking are comparison baselines.\n"
    path.write_text(text, encoding="utf-8")
