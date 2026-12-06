"""Evaluate ranking models, end-to-end scoring, and duplicate detection."""

from __future__ import annotations

import argparse
import random
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.bugsim.similarity import SimilarityIndex
from src.ml.features import create_pair_features_batch
from src.ml.profiles import build_profiles, resolved_history_as_of
from src.scoring.config import DUPLICATE_COSINE_THRESHOLD
from src.scoring.engine import final_rank

SEED = 42


def duplicate_detection_metrics(bugs: pd.DataFrame) -> dict:
    rng = random.Random(SEED)
    docs = (bugs["title"].fillna("").astype(str) + " " + bugs["description"].fillna("").astype(str)).tolist()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 sublinear_tf=True, min_df=2)
    matrix = vectorizer.fit_transform(docs)
    positions = {int(bug_id): index for index, bug_id in enumerate(bugs["bug_id"])}
    positive = set()
    by_title = {}
    for idx, row in bugs.iterrows():
        if row.get("dupe_of") is not None and not pd.isna(row.get("dupe_of")):
            target = positions.get(int(row["dupe_of"]))
            if target is not None and target != idx:
                positive.add(tuple(sorted((int(idx), int(target)))))
        title = str(row.get("title", "")).strip()
        if title:
            previous = by_title.setdefault(title, [])
            for other in previous:
                positive.add(tuple(sorted((int(idx), int(other)))))
            previous.append(int(idx))
    if not positive:
        raise ValueError("No duplicate links or identical-summary pairs are available for evaluation")
    positives = list(positive)
    target_n = min(len(positives), 5000)
    positives = rng.sample(positives, target_n)
    positive_set = set(positive)
    negative = set()
    attempts = 0
    while len(negative) < target_n and attempts < target_n * 30:
        a, b = rng.sample(range(len(bugs)), 2)
        pair = tuple(sorted((a, b)))
        if pair not in positive_set:
            negative.add(pair)
        attempts += 1
    pairs = positives + list(negative)
    left = matrix[[pair[0] for pair in pairs]]
    right = matrix[[pair[1] for pair in pairs]]
    scores = np.asarray(left.multiply(right).sum(axis=1)).ravel()
    labels = np.asarray([1] * len(positives) + [0] * len(negative))
    thresholds = {}
    for threshold in (0.5, 0.6, 0.7, 0.8):
        predicted = scores >= threshold
        tp = int(np.sum(predicted & (labels == 1)))
        fp = int(np.sum(predicted & (labels == 0)))
        fn = int(np.sum(~predicted & (labels == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        thresholds[str(threshold)] = {"precision": precision, "recall": recall,
                                      "f1": f1, "true_positive": tp,
                                      "false_positive": fp, "false_negative": fn}
    return {"dataset_label": bugs.attrs.get("dataset_label", "UNKNOWN"),
            "positive_pairs": len(positives), "negative_pairs": len(negative),
            "thresholds": thresholds}


def time_based_assignment_evaluation(bugs: pd.DataFrame, train_fraction: float = 0.8) -> dict:
    """Compare configured scoring with an older-data frequency ranking.

    The TF-IDF vocabulary and developer histories are fitted only on the older
    partition. Workload is left unknown because the canonical dataset does not
    include verified assignment-event timestamps for historical workload.
    """
    if not 0.0 < float(train_fraction) < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    required = {"bug_id", "created_at", "resolved_at", "status", "assignee",
                "title", "description", "product", "component"}
    missing = required - set(bugs.columns)
    if missing:
        raise ValueError(f"Evaluation data is missing required fields: {sorted(missing)}")
    data = bugs.drop_duplicates(subset="bug_id", keep="last").copy()
    data["_created"] = pd.to_datetime(data["created_at"], utc=True, errors="coerce")
    data = data[data["_created"].notna()].sort_values("_created").reset_index(drop=True)
    if len(data) < 20:
        raise ValueError("At least 20 timestamped bugs are required for an 80/20 chronological split")
    cutoff_index = int(len(data) * train_fraction)
    if cutoff_index < 10 or cutoff_index >= len(data):
        raise ValueError("The chronological split must leave at least 10 training bugs and one test bug")
    train = data.iloc[:cutoff_index].drop(columns=["_created"]).copy()
    test = data.iloc[cutoff_index:].copy()
    cutoff = test.iloc[0]["_created"]
    history = resolved_history_as_of(train, cutoff)
    if history.empty:
        raise ValueError("The older training partition has no resolved assigned bugs before the test cutoff")
    profiles = build_profiles(history, db_path=False, as_of=cutoff)
    similarity_index = SimilarityIndex().fit(history)
    test = test[test["status"].astype(str).str.upper().isin({"RESOLVED", "VERIFIED", "CLOSED"})
                & test["assignee"].notna()]
    if test.empty:
        raise ValueError("The newest 20% contains no resolved test bugs with known assignees")

    actuals, configured_rankings, frequency_rankings = [], [], []
    frequency = history["assignee"].astype(str).value_counts().to_dict()
    developer_ids = profiles["developer_ids"]
    workload_unknown = {developer_id: None for developer_id in developer_ids}
    for _, row in test.iterrows():
        bug = row.drop(labels=["_created"]).to_dict()
        similar = similarity_index.find(
            bug.get("title", ""), bug.get("description", ""),
            bug.get("product"), bug.get("component"), top_k=3,
            min_cosine_similarity=DUPLICATE_COSINE_THRESHOLD,
        )
        features = create_pair_features_batch(bug, developer_ids, profiles, similar)
        candidates = []
        for developer_id, feature_row in zip(developer_ids, features, strict=True):
            profile = profiles["profiles"].get(developer_id, {})
            evidence = dict(feature_row)
            evidence["total_resolved"] = float(profile.get("total_resolved", 0))
            candidates.append({"developer_id": developer_id,
                               "relevance_score": float(feature_row.get("tfidf_sim", 0.0)),
                               "feature_evidence": evidence})
        ranked = final_rank(candidates, bug, similar, workload_unknown, top_k=len(candidates))
        configured_rankings.append([item["developer_id"] for item in ranked])
        frequency_rankings.append(sorted(developer_ids,
                                         key=lambda dev: (-int(frequency.get(dev, 0)), dev)))
        actuals.append(str(bug.get("assignee") or ""))

    return {
        "dataset_label": bugs.attrs.get("dataset_label")
        or (str(bugs["dataset_label"].dropna().iloc[0])
            if "dataset_label" in bugs and bugs["dataset_label"].notna().any()
            else "UNSPECIFIED_DATASET"),
        "train_bugs": len(train), "test_bugs": len(test),
        "cutoff": cutoff.isoformat(),
        "configured_scoring": assignment_ranking_metrics(actuals, configured_rankings),
        "frequency_baseline": assignment_ranking_metrics(actuals, frequency_rankings),
    }


def assignment_ranking_metrics(actuals: list[str], rankings: list[list[str]],
                               ks: tuple[int, ...] = (1, 3, 5)) -> dict:
    """Top-K hit rates, P/R@K, MRR and NDCG for one known assignee per bug."""
    count = len(actuals)
    if count == 0 or len(rankings) != count:
        raise ValueError("actuals and rankings must contain the same nonzero number of bugs")
    reciprocal_ranks, ndcg = [], []
    output = {f"top{key}": 0.0 for key in ks}
    precision_values = {key: [] for key in ks}
    for actual, ranking in zip(actuals, rankings, strict=True):
        position = ranking.index(actual) + 1 if actual in ranking else None
        reciprocal_ranks.append(1.0 / position if position else 0.0)
        ndcg.append(1.0 / np.log2(position + 1) if position else 0.0)
        for key in ks:
            hit = position is not None and position <= key
            output[f"top{key}"] += float(hit)
            precision_values[key].append(float(hit) / min(key, len(ranking)) if ranking else 0.0)
    for key in ks:
        hits = output[f"top{key}"]
        output[f"top{key}"] = float(hits / count)
        output[f"precision@{key}"] = float(np.mean(precision_values[key]))
        # Each report has one relevant (historical assignee) developer.
        output[f"recall@{key}"] = float(hits / count)
        output[f"ndcg@{key}"] = float(np.mean([
            (1.0 / np.log2(ranking.index(actual) + 2)
             if actual in ranking and ranking.index(actual) + 1 <= key else 0.0)
            for actual, ranking in zip(actuals, rankings, strict=True)
        ]))
    output["mrr"] = float(np.mean(reciprocal_ranks))
    output["ndcg"] = float(np.mean(ndcg))
    output["evaluated_bugs"] = count
    return output


def ranking_markdown(evaluation: dict) -> str:
    columns = ("top1", "top3", "top5", "mrr", "precision@1", "precision@3",
               "precision@5", "recall@1", "recall@3", "recall@5",
               "ndcg@1", "ndcg@3", "ndcg@5")
    text = (f"# Time-based assignment ranking evaluation\n\n"
            f"Dataset label: **{evaluation['dataset_label']}**. This label was taken from the input when available; ")
    text += "UNSPECIFIED_DATASET must not be interpreted as verified Eclipse data.\n\n"
    text += (f"Chronological split: {evaluation['train_bugs']} older bugs for training history and "
             f"{evaluation['test_bugs']} bugs in the newest 20%; cutoff `{evaluation['cutoff']}`. "
             "Open workload is unknown in this offline evaluation because historical assignment timestamps are unavailable.\n\n")
    text += "| ranking | evaluated bugs | " + " | ".join(columns) + " |\n"
    text += "| --- | ---: | " + " | ".join(["---:"] * len(columns)) + " |\n"
    for label, key in (("Configured scoring", "configured_scoring"),
                       ("Frequency baseline", "frequency_baseline")):
        metrics = evaluation[key]
        text += f"| {label} | {metrics['evaluated_bugs']} | "
        text += " | ".join(f"{metrics[column]:.4f}" for column in columns) + " |\n"
    return text


def main():
    parser = argparse.ArgumentParser(description="Read-only chronological ranking evaluation")
    parser.add_argument("--input", default="data/processed/bugs.parquet",
                        help="Processed CSV or Parquet bug data (default: data/processed/bugs.parquet)")
    parser.add_argument("--output", help="Optional Markdown output path; existing files are never overwritten")
    parser.add_argument("--json-output", help="Optional JSON output path; existing files are never overwritten")
    args = parser.parse_args()
    input_path = Path(args.input)
    if input_path.suffix.casefold() == ".csv":
        bugs = pd.read_csv(input_path)
    elif input_path.suffix.casefold() in {".parquet", ".pq"}:
        bugs = pd.read_parquet(input_path)
    else:
        raise ValueError("--input must point to a CSV or Parquet file")
    evaluation = time_based_assignment_evaluation(bugs)
    text = ranking_markdown(evaluation)
    if args.output:
        output_path = Path(args.output)
        if output_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing evaluation output: {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    if args.json_output:
        json_output_path = Path(args.json_output)
        if json_output_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing evaluation JSON: {json_output_path}")
        json_output_path.parent.mkdir(parents=True, exist_ok=True)
        saved_evaluation = dict(evaluation)
        saved_evaluation["last_updated"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        json_output_path.write_text(json.dumps(saved_evaluation, indent=2), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
