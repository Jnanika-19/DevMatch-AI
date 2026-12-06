"""Load validated scoring settings from the repository's config.yaml."""

from pathlib import Path

import yaml


CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"
with CONFIG_PATH.open("r", encoding="utf-8") as _config_file:
    _CONFIG = yaml.safe_load(_config_file) or {}

_ranking = _CONFIG.get("ranking", {})
WEIGHTS = dict(_ranking.get("weights", {}))
HYBRID_WEIGHTS = dict(_ranking.get("hybrid_weights", {}))
if not WEIGHTS or not HYBRID_WEIGHTS:
    raise ValueError("config.yaml must define ranking.weights and ranking.hybrid_weights")
for _name, _weights in (("weights", WEIGHTS), ("hybrid_weights", HYBRID_WEIGHTS)):
    if any(float(value) < 0 for value in _weights.values()) or abs(sum(_weights.values()) - 1.0) > 1e-6:
        raise ValueError(f"ranking.{_name} must be nonnegative and sum to 1")

SEMANTIC_MIN_HISTORY = int(_ranking.get("semantic_min_history", 2))
RECENCY_HALF_LIFE_DAYS = float(_ranking.get("recency_half_life_days", 180.0))
# Compatibility name for callers that still pass a decay-days parameter.
RECENCY_DECAY_DAYS = RECENCY_HALF_LIFE_DAYS
RECENCY_MISSING_SCORE = float(_ranking.get("recency_missing_score", 0.1))
WORKLOAD_CAPACITY = float(_ranking.get("workload_capacity", 10.0))
WORKLOAD_UNKNOWN_SCORE = float(_ranking.get("workload_unknown_score", 0.8))
COLD_START_RESOLVED_THRESHOLD = int(_ranking.get("cold_start_history_threshold", 3))
CONFIDENCE_RECOMMENDED = float(_ranking.get("confidence_recommended", 0.6))
CONFIDENCE_LOW = float(_ranking.get("confidence_low", 0.3))
DUPLICATE_COSINE_THRESHOLD = float(_CONFIG.get("duplicate_detection", {}).get("cosine_threshold", 0.5))
DUPLICATE_TOP_K = int(_CONFIG.get("duplicate_detection", {}).get("top_k", 3))

if RECENCY_HALF_LIFE_DAYS <= 0 or COLD_START_RESOLVED_THRESHOLD < 1:
    raise ValueError("recency half-life and cold-start threshold must be positive")
if not 0.0 <= DUPLICATE_COSINE_THRESHOLD <= 1.0 or DUPLICATE_TOP_K != 3:
    raise ValueError("duplicate cosine threshold must be in [0, 1] and top_k must be 3")
