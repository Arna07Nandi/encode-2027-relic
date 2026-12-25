"""Leak-free Trend Scout topic vocabulary and weekly panel features.

Vocabulary fits on seen-creator train posts only. Tags come first, title
bigrams/unigrams are fallback only. Features at date t use only posts < t;
view features use posts <= t - 7d. Smoothing is +5.0 (baselines.py).
"""

import bisect
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np

from src.data.prepare_splits import DEFAULT_LAG_DAYS, DEFAULT_WINDOW, parse_dt
from src.models.trend_stopwords import DOMAIN_ACRONYMS, STOPWORDS  # noqa: F401
from src.models.trend_vocab import _panel_and_counts, _tokens, build_topic_vocab  # noqa: F401

TOP_K_DEFAULT, TOP_K_MIN, TOP_K_MAX = 60, 40, 80
MIN_TOPIC_CREATORS = 5
MIN_ELIGIBLE_TOPICS = 40
WINDOW_DAYS = 28
SMOOTHING = 5.0
LAG_DAYS = DEFAULT_LAG_DAYS
USUAL_WINDOW = DEFAULT_WINDOW
PANEL_FEATURES = [
    "prev_4w", "prev_8w_to_4w", "prev_12w_to_8w", "last_month_growth",
    "log_last_month_growth", "week1_posts", "week2_posts", "week3_posts",
    "week4_posts", "recent_acceleration", "ratio_to_16w_baseline",
    "unique_creators_4w", "unique_creators_8w_to_4w", "creator_growth",
    "posts_per_creator_4w", "new_creators_entering_4w", "demand_pull_lift",
    "demand_pull_lift_delta", "log_median_views_4w", "month_sin", "month_cos",
    "week_of_year_sin", "week_of_year_cos",
]


def to_dt(value):
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    dt = parse_dt(value)
    if dt is None:
        raise ValueError(f"Invalid datetime value: {value!r}")
    return dt


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")



def _post_views(post):
    raw = post.get("view_count", post.get("views", 0.0))
    try:
        value = float(0.0 if raw is None else raw)
    except (TypeError, ValueError):
        value = 0.0
    return value if math.isfinite(value) and value >= 0.0 else 0.0


def build_topic_index(posts, topics):
    """Per-topic sorted arrays plus leak-free per-post usual-result lifts."""
    topic_set = set(topics)
    if not topic_set:
        return {}
    prepared, by_creator = [], defaultdict(list)
    for pos, post in enumerate(posts):
        dt = to_dt(post.get("published_at"))
        cid = str(post.get("channel_id") or "")
        view = _post_views(post)
        prepared.append((dt, cid, view, _tokens(post) & topic_set))
        by_creator[cid].append((dt, view, pos))
    usuals = [None] * len(prepared)
    for items in by_creator.values():
        items.sort(key=lambda item: (item[0], item[2]))
        dts, views = [item[0] for item in items], [item[1] for item in items]
        for dt, _view, pos in items:
            last = bisect.bisect_right(dts, dt - timedelta(days=LAG_DAYS)) - 1
            if last + 1 >= USUAL_WINDOW:
                usuals[pos] = float(np.median(views[last + 1 - USUAL_WINDOW:last + 1]))
    buckets = defaultdict(list)
    for pos, (dt, cid, view, toks) in enumerate(prepared):
        usual = usuals[pos]
        lift = math.log((view + 1.0) / (usual + 1.0)) if usual is not None else None
        for token in sorted(toks):
            buckets[token].append((dt, cid, view, lift))
    index = {}
    for token, rows in buckets.items():
        rows.sort(key=lambda r: (r[0], r[1]))
        index[token] = {
            "times": [r[0] for r in rows], "cids": [r[1] for r in rows],
            "views": [r[2] for r in rows], "lifts": [r[3] for r in rows],
        }
    return index


def count_topic_posts(index, topic, start, end):
    rec = index.get(topic)
    start, end = to_dt(start), to_dt(end)
    if not rec or end <= start:
        return 0
    times = rec["times"]
    return bisect.bisect_left(times, end) - bisect.bisect_left(times, start)



def panel_features_at(date_t, posts_before_t, topics, min_eligible=MIN_ELIGIBLE_TOPICS):
    """Leak-free panel features at date t from posts strictly before t."""
    t = to_dt(date_t)
    filtered = [p for p in posts_before_t if to_dt(p.get("published_at")) < t]
    index = build_topic_index(filtered, topics)
    panel = _panel_and_counts(index, t, list(topics), min_eligible=min_eligible)
    eligible = panel["eligible_topics"]
    return {
        "date_utc": iso(t),
        "eligible_topics": eligible,
        "features": {
            token: dict(zip(PANEL_FEATURES, panel["features"][token])) for token in eligible
        },
        "counts": {
            token: {"prev_4w": panel["prev_4w"][token], "prev_8w_to_4w": panel["prev_8w_to_4w"][token]}
            for token in eligible
        },
    }
