"""Leak-free Trend Scout topic vocabulary and weekly panel features.

Vocabulary fits on seen-creator train posts only. Features at date t use only
posts < t; view features use posts <= t - 7d. Smoothing is +5.0 (baselines.py).
"""

import bisect
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np

from src.data.prepare_splits import DEFAULT_LAG_DAYS, DEFAULT_WINDOW, parse_dt

TOP_K_DEFAULT, TOP_K_MIN, TOP_K_MAX = 60, 40, 80
MIN_TOPIC_CREATORS = 5
MIN_ELIGIBLE_TOPICS = 25
WINDOW_DAYS = 28
SMOOTHING = 5.0
LAG_DAYS = DEFAULT_LAG_DAYS
USUAL_WINDOW = DEFAULT_WINDOW
STOPWORDS = frozenset(
    "shorts short viral youtube video videos fyp trending subscribe likes shortsfeed "
    "reels reel explorepage likecomment share follow a an the and or of to in on at "
    "for with from by as is are was were be been being this that these those it its "
    "you your my me we our they them he she his her how what why when where who which "
    "vs ive im dont".split()
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_HASHTAG_RE = re.compile(r"#(\w+)")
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


def _clean_words(text):
    return [
        w for w in _WORD_RE.findall(str(text).lower())
        if len(w) >= 2 and not w.isdigit() and w not in STOPWORDS
    ]


def _tokens(post):
    """Normalized topic tokens from tags, with title hashtag/keyword fallback."""
    tags = post.get("tags")
    if isinstance(tags, str):
        parts = [p for p in re.split(r"[,;|]", tags) if p.strip()]
    elif isinstance(tags, (list, tuple, set)):
        parts = [str(p) for p in tags if str(p).strip()]
    else:
        parts = []
    out = set()
    for part in parts:
        words = _clean_words(part)
        for i, w in enumerate(words):
            out.add(w)
            if i + 1 < len(words):
                out.add(f"{w} {words[i + 1]}")
    title = str(post.get("title") or "")
    for tag in _HASHTAG_RE.findall(title.lower()):
        if len(tag) >= 2 and tag not in STOPWORDS and not tag.isdigit():
            out.add(tag)
    if len(out) < 2:
        words = [w for w in _clean_words(title) if len(w) >= 3]
        for i, w in enumerate(words):
            out.add(w)
            if i + 1 < len(words):
                out.add(f"{w} {words[i + 1]}")
    return out


def build_topic_vocab(posts, top_k=TOP_K_DEFAULT, min_creators=MIN_TOPIC_CREATORS):
    """Deterministic top-K tokens seen in >= min_creators distinct creators."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (TOP_K_MIN <= top_k <= TOP_K_MAX):
        raise ValueError(f"top_k must be an integer in {TOP_K_MIN}..{TOP_K_MAX}")
    if isinstance(min_creators, bool) or not isinstance(min_creators, int) or min_creators < 1:
        raise ValueError("min_creators must be an integer >= 1")
    creators, counts = defaultdict(set), Counter()
    for post in posts:
        cid = str(post.get("channel_id") or "")
        for token in _tokens(post):
            creators[token].add(cid)
            counts[token] += 1
    eligible = [
        (len(cids), counts[token], token)
        for token, cids in creators.items() if len(cids) >= min_creators
    ]
    eligible.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [token for _, _, token in eligible[:top_k]]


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


def _panel_and_counts(index, t, topics, min_eligible=MIN_ELIGIBLE_TOPICS, need_next=False):
    day = timedelta(days=1)
    empty = {"times": [], "cids": [], "views": [], "lifts": []}

    def bounds(rec, start, end):
        if end <= start:
            return 0, 0
        times = rec["times"]
        return bisect.bisect_left(times, start), bisect.bisect_left(times, end)

    def count(rec, start, end):
        b0, b1 = bounds(rec, start, end)
        return b1 - b0

    ma = 2.0 * math.pi * (t.month - 1) / 12.0
    wa = 2.0 * math.pi * (t.isocalendar()[1] - 1) / 52.0
    base, rows = [], {}
    for token in topics:
        rec = index.get(token) or empty
        p4, p8 = count(rec, t - 28 * day, t), count(rec, t - 56 * day, t - 28 * day)
        base.append((token, p4, p8))
        p12 = count(rec, t - 84 * day, t - 56 * day)
        w = [count(rec, t - 7 * k * day, t - 7 * (k - 1) * day) for k in (1, 2, 3, 4)]
        mean16 = count(rec, t - 112 * day, t) / 4.0
        s4, e4 = bounds(rec, t - 28 * day, t)
        s8, e8 = bounds(rec, t - 56 * day, t - 28 * day)
        c4, c8 = set(rec["cids"][s4:e4]), set(rec["cids"][s8:e8])
        u4, u8 = len(c4), len(c8)
        sr, er = bounds(rec, t - 35 * day, t - 7 * day)
        sp, ep = bounds(rec, t - 63 * day, t - 35 * day)
        rl = [x for x in rec["lifts"][sr:er] if x is not None]
        pl = [x for x in rec["lifts"][sp:ep] if x is not None]
        rv = rec["views"][sr:er]
        lift = float(np.median(rl)) if rl else 0.0
        prev_lift = float(np.median(pl)) if pl else None
        delta = float(lift - prev_lift) if (prev_lift is not None and rl) else 0.0
        log_views = math.log1p(float(np.median(rv))) if rv else 0.0
        growth = (p4 + SMOOTHING) / (p8 + SMOOTHING)
        rows[token] = [
            float(p4), float(p8), float(p12), float(growth), math.log(growth),
            float(w[0]), float(w[1]), float(w[2]), float(w[3]),
            (w[0] + w[1] + 2.0) / (w[2] + w[3] + 2.0), p4 / (mean16 + 1.0),
            float(u4), float(u8), (u4 + 2.0) / (u8 + 2.0), p4 / (u4 + 1.0),
            float(len(c4 - c8)), lift, delta, log_views,
            math.sin(ma), math.cos(ma), math.sin(wa), math.cos(wa),
        ]
    eligible = [token for token, p4, p8 in base if p4 >= 3 or p8 >= 3]
    if len(eligible) < min_eligible:
        chosen = set(eligible)
        extras = sorted(
            ((token, p4, p8) for token, p4, p8 in base if token not in chosen),
            key=lambda item: (-(item[1] + item[2]), item[0]),
        )
        for token, _, _ in extras:
            if len(eligible) >= min_eligible:
                break
            eligible.append(token)
    eligible.sort()
    return {
        "eligible_topics": eligible,
        "features": {token: rows[token] for token in eligible},
        "prev_4w": {token: p4 for token, p4, _ in base},
        "prev_8w_to_4w": {token: p8 for token, _, p8 in base},
        "next_4w": {
            token: (count(index.get(token) or empty, t, t + 28 * day) if need_next else 0)
            for token in eligible
        },
    }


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
