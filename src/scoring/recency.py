"""Recency scoring, preferring activity on the requested component."""

from __future__ import annotations

from datetime import datetime, timezone
import math

from src.scoring.config import RECENCY_HALF_LIFE_DAYS, RECENCY_MISSING_SCORE


def recency(last_activity_at: str | None, now: datetime | None = None,
            decay_days: float = RECENCY_HALF_LIFE_DAYS) -> tuple[float, bool, float | None]:
    """Return half-life decay, missing flag, and age in days.

    ``decay_days`` is retained as a compatibility parameter and now denotes the
    half-life: activity contributes half its value after this many days.
    """
    if not last_activity_at:
        return RECENCY_MISSING_SCORE, True, None
    try:
        last = datetime.fromisoformat(str(last_activity_at).replace("Z", "+00:00"))
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        days = max(0.0, (current - last).total_seconds() / 86400)
        return math.pow(0.5, days / max(float(decay_days), 1e-9)), False, days
    except (ValueError, TypeError, OverflowError):
        return RECENCY_MISSING_SCORE, True, None


def recency_for_profile(profile: dict, product: str | None, component: str | None,
                        now: datetime | None = None):
    key = f"{str(product or 'unknown').casefold()}\u241f{str(component or 'unknown').casefold()}"
    cstats = profile.get("component_stats", {}).get(key, {})
    pstats = profile.get("product_stats", {}).get(str(product or 'unknown').casefold(), {})
    if cstats.get("last_activity_at"):
        score, missing, days = recency(cstats["last_activity_at"], now)
        return score, missing, days, "component"
    score, missing, days = recency(pstats.get("last_activity_at"), now)
    return score, missing, days, "product" if pstats.get("last_activity_at") else "missing"


def activity_category(days: float | None) -> str:
    """Categorize activity recency into human-auditable status."""
    if days is None:
        return "missing"
    if days <= 30.0:
        return "very_recent"
    if days <= 90.0:
        return "recent"
    if days <= 180.0:
        return "moderate"
    if days <= 365.0:
        return "low"
    return "inactive_outdated"
