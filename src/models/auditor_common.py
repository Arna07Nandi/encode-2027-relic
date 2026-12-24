"""Shared constants and helpers for Campaign Auditor signals."""

import bisect
import math
import re
from datetime import datetime, timedelta, timezone

import numpy as np

from src.data.prepare_splits import DEFAULT_LAG_DAYS, parse_dt
from src.models.topic_swap_signals import (  # noqa: F401
    TOPIC_SWAP_POST_COUNT,
    doc_text,
    fit_vectorizers,
    topic_swap_score,
)

SPIKE_WINDOW_DAYS = 14
AUDITOR_FLAG_COUNT = 10
DAY_SECONDS = 86400.0
SIGNAL_KEYS = ("spike", "engagement", "deletion", "topic_swap")
REASON_ORDER = ("spike", "deletion", "topic_swap")
SPIKE_FEATURES = (
    "local_window_min_view_lift", "local_window_med_view_lift", "local_step_boxcar",
    "window_consec_jump", "local_min_vpl_lift", "local_med_vpl_lift",
    "global_min_vpl_lift",
)
DELETION_FEATURES = (
    "max_gap_fraction", "top1_to_top2_gap_ratio", "local_missing_posts",
    "gap_span_x_missing", "interior_max_gap_fraction",
)
TOPIC_SWAP_FEATURES = (
    "topic_swap_score", "tfidf_cosine_distance", "category_shift", "vocab_novelty",
)
_ISO_DUR_RE = re.compile(
    r"^PT(?:(\d+(?:\.?\d+)?)H)?(?:(\d+(?:\.?\d+)?)M)?(?:(\d+(?:\.?\d+)?)S)?$",
    re.I,
)

CONTEXT_POSTS = 8
MIN_CONTEXT_POSTS = 4
MIN_VALID_LIKES_CREATOR = 6
MIN_VALID_LIKES_WINDOW = 2
MIN_VALID_LIKES_CONTEXT = 4
VPL_MAD_FLOOR = 0.15


def _to_dt(value):
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    dt = parse_dt(value)
    if dt is None:
        raise ValueError(f"Invalid datetime value: {value!r}")
    return dt


def _views(post):
    raw = post.get("view_count", post.get("views", 0.0))
    try:
        value = float(0.0 if raw is None else raw)
    except (TypeError, ValueError):
        value = 0.0
    return value if math.isfinite(value) and value >= 0.0 else 0.0


def _likes(post):
    try:
        value = float(post.get("like_count", 0.0) or 0.0)
    except (TypeError, ValueError):
        value = 0.0
    return value if math.isfinite(value) and value >= 0.0 else 0.0


def _engagement_total(post):
    total = 0.0
    for key in ("like_count", "comment_count"):
        try:
            value = float(post.get(key) or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        if math.isfinite(value) and value > 0.0:
            total += value
    return total


def _chrono(posts):
    decorated = [(_to_dt(p["published_at"]), i, p) for i, p in enumerate(posts)]
    decorated.sort(key=lambda item: (item[0], item[1]))
    return decorated


def _median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    return 0.5 * (ordered[(n - 1) // 2] + ordered[n // 2])


def _window_ranges(dts, min_outside=5):
    window = timedelta(days=SPIKE_WINDOW_DAYS)
    ranges, n = [], len(dts)
    for i in range(n):
        if i > 0 and dts[i] == dts[i - 1]:
            continue
        j = i
        while j < n and dts[j] < dts[i] + window:
            j += 1
        if j - i >= 2 and n - (j - i) >= min_outside:
            ranges.append((i, j))
    return ranges


def _duration_seconds(post):
    raw = post.get("duration")
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        value = float(raw)
        return value if math.isfinite(value) and value >= 0.0 else None
    text = str(raw).strip()
    match = _ISO_DUR_RE.match(text)
    if match and any(match.groups()):
        h, m, s = (float(x) if x else 0.0 for x in match.groups())
        return h * 3600.0 + m * 60.0 + s
    if ":" in text:
        try:
            parts = [float(p) for p in text.split(":")]
        except ValueError:
            return None
        total = 0.0
        for part in parts:
            total = total * 60.0 + part
        return total
    try:
        value = float(text)
        return value if math.isfinite(value) and value >= 0.0 else None
    except ValueError:
        return None


def _is_short(post):
    seconds = _duration_seconds(post)
    return seconds is not None and seconds <= 60.0


def _format_groups(chrono):
    short = [item for item in chrono if _is_short(item[2])]
    long_form = [item for item in chrono if not _is_short(item[2])]
    if len(short) >= 5 and len(long_form) >= 5:
        return [short, long_form]
    return [chrono]


def _usuals(dts, views):
    usuals = []
    for dt in dts:
        last = bisect.bisect_right(dts, dt - timedelta(days=DEFAULT_LAG_DAYS)) - 1
        usuals.append(_median(views[last - 9:last + 1]) if last + 1 >= 10 else None)
    return usuals


__all__ = [name for name in globals() if not name.startswith("__")]
