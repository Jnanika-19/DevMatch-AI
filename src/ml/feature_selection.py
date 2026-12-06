"""Adaptive feature selection using mutual information, trees, and grouped CV."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from src.ml.features import FEATURE_NAMES


def select_features(X, y, groups=None, seed: int = 42) -> dict:
    """Select a CV-tuned score quantile and also return a fixed top-five baseline."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    if X.ndim != 2 or not X.shape[1]:
        raise ValueError("Feature matrix must contain at least one column")
    if X.shape[0] < 4 or len(np.unique(y)) < 2:
        chosen = list(range(min(5, X.shape[1])))
        return {"indices": chosen, "scores": [0.0] * X.shape[1],
                "fixed_top5_indices": chosen, "quantile": 0.0, "cv_f1": None}
    mi = mutual_info_classif(X, y, random_state=seed)
    forest = RandomForestClassifier(n_estimators=100, random_state=seed,
                                    class_weight="balanced", n_jobs=-1)
    forest.fit(X, y)
    scores = 0.5 * _scale(mi) + 0.5 * _scale(forest.feature_importances_)
    fixed = np.argsort(scores)[::-1][:min(5, X.shape[1])]
    groups = np.asarray(groups if groups is not None else np.arange(len(y)))
    unique_groups = len(np.unique(groups))
    if unique_groups < 3:
        quantile = 0.5
        selected = _quantile_subset(scores, quantile)
        return {"indices": selected, "scores": scores.tolist(),
                "fixed_top5_indices": fixed.tolist(), "quantile": quantile, "cv_f1": None}
    n_splits = min(3, unique_groups)
    cv = GroupKFold(n_splits=n_splits)
    # The quantile grows with feature count relative to available examples.
    adaptive = min(0.8, max(0.3, X.shape[1] / max(X.shape[0], 1)))
    quantiles = sorted(set([max(0.2, adaptive * 0.7), adaptive, min(0.9, adaptive * 1.3)]))
    best_q, best_score = quantiles[0], -1.0
    for quantile in quantiles:
        selected = _quantile_subset(scores, quantile)
        fold_scores = []
        for train_idx, valid_idx in cv.split(X, y, groups):
            if len(np.unique(y[train_idx])) < 2:
                continue
            estimator = RandomForestClassifier(n_estimators=80, random_state=seed,
                                               class_weight="balanced", n_jobs=-1)
            estimator.fit(X[train_idx][:, selected], y[train_idx])
            predicted = estimator.predict(X[valid_idx][:, selected])
            fold_scores.append(f1_score(y[valid_idx], predicted, zero_division=0))
        score = float(np.mean(fold_scores)) if fold_scores else 0.0
        if score > best_score:
            best_q, best_score = quantile, score
    selected = _quantile_subset(scores, best_q)
    return {"indices": selected, "scores": scores.tolist(),
            "fixed_top5_indices": fixed.tolist(), "quantile": float(best_q),
            "cv_f1": float(best_score)}


def _scale(values):
    values = np.asarray(values, dtype=float)
    maximum = float(values.max()) if values.size else 0.0
    return values / maximum if maximum > 0 else np.zeros_like(values)


def _quantile_subset(scores, quantile):
    threshold = float(np.quantile(scores, quantile))
    selected = np.flatnonzero(scores >= threshold).tolist()
    if not selected:
        selected = [int(np.argmax(scores))]
    return selected


def feature_names(indices):
    return [FEATURE_NAMES[int(index)] for index in indices]
