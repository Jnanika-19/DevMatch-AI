"""Capacity-aware workload adjustment with explicit unknown handling."""

from src.scoring.config import WORKLOAD_CAPACITY, WORKLOAD_UNKNOWN_SCORE


def workload_factor(open_bug_count: int | None, capacity: float = WORKLOAD_CAPACITY) -> tuple[float, str]:
    """Calculate workload multiplier and status.

    Unknown workload returns neutral (0.80) to avoid fabricating data.
    Excessive workload (>capacity) is penalized with a reciprocal capacity decay.
    """
    if open_bug_count is None:
        return WORKLOAD_UNKNOWN_SCORE, "unknown"
    count = max(0, int(open_bug_count))
    factor = 1.0 / (1.0 + count / max(float(capacity), 1e-9))
    return factor, "known"


def workload_category(open_bug_count: int | None, capacity: float = WORKLOAD_CAPACITY) -> str:
    """Return human-readable workload tier."""
    if open_bug_count is None:
        return "unknown"
    count = max(0, int(open_bug_count))
    if count == 0:
        return "light"
    if count <= capacity * 0.5:
        return "manageable"
    if count <= capacity:
        return "moderate"
    if count <= capacity * 1.5:
        return "heavy"
    return "excessive"
