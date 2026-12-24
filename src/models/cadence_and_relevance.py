"""Cadence and relevance helpers for Agent 4 spending-plan MILP."""

import math
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Tuple


def _parse_dt(value) -> datetime:
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


def compute_brief_relevance(
    history_by_creator: Dict[str, List[dict]],
    brief_text: Optional[str] = None,
) -> Dict[str, float]:
    """Compute relevance scores from brief text using keyword overlap."""
    if brief_text is None or not brief_text.strip():
        return {cid: 1.0 for cid in history_by_creator}
    words = set(brief_text.lower().split())
    relevance = {}
    for cid, posts in history_by_creator.items():
        text_blob = " ".join(
            str(p.get("title", "")) + " " + str(p.get("description", "")) for p in posts
        ).lower()
        overlap = sum(1 for w in words if w in text_blob)
        score = 1.0 + 0.1 * overlap
        relevance[cid] = float(min(score, 2.0))
    return relevance


def estimate_delivery_probs(
    publish_dates: Iterable, d: datetime, window_days: int = 28
) -> Tuple[float, float, float]:
    """Estimate delivery probabilities p1, p2, p3 for posts at cadence."""
    dates = sorted(_parse_dt(x) for x in publish_dates)
    if not dates:
        return (1.0, 1.0, 1.0)
    # Intervals between consecutive posts.
    gaps = [(dates[i + 1] - dates[i]).days for i in range(len(dates) - 1)]
    if not gaps:
        return (1.0, 1.0, 1.0)
    median_gap = sorted(gaps)[len(gaps) // 2]
    # Cadence tiers.
    if median_gap <= 3:
        p1, p2, p3 = 0.95, 0.90, 0.85
    elif median_gap <= 7:
        p1, p2, p3 = 0.90, 0.80, 0.70
    elif median_gap <= 14:
        p1, p2, p3 = 0.80, 0.65, 0.50
    else:
        p1, p2, p3 = 0.70, 0.50, 0.35
    # Adjust for recency: older last post lowers p1.
    last = dates[-1]
    age = (d - last).days
    if age > 14:
        p1 = max(0.3, p1 - 0.02 * (age - 14))
    return (float(p1), float(p2), float(p3))