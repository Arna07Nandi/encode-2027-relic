"""Signal functions for Campaign Auditor (Agent 3).

Spike: sustained 14-day block elevation inside each format group (Short vs
non-Short), robust to single-post viral hits. Deletion: local cadence-break
geometry. Topic swap: re-exported unchanged from topic_swap_signals.py. Inputs
are never mutated. views_only zeroes all engagement-dependent features.
"""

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
    "window_min_view_lift", "window_median_view_lift", "window_consec_jump",
    "window_min_vpl_excess", "window_median_vpl_excess",
)
DELETION_FEATURES = (
    "max_gap_fraction", "top1_to_top2_gap_ratio", "local_missing_posts",
    "gap_span_x_missing", "interior_max_gap_fraction",
)
TOPIC_SWAP_FEATURES = (
    "topic_swap_score", "tfidf_cosine_distance", "category_shift", "vocab_novelty",
)
_ISO_DUR_RE = re.compile(
    r"^PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?$", re.I
)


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


def _leave_out_median(values, pos_map, removed):
    n = len(values)
    removed = sorted(pos_map[i] for i in removed)
    remaining = n - len(removed)
    if remaining <= 0:
        return 0.0

    def kth(rank):
        idx = rank
        for r in removed:
            if r <= idx:
                idx += 1
            else:
                break
        return values[idx]

    return 0.5 * (kth((remaining - 1) // 2) + kth(remaining // 2))


def _sorted_positions(values):
    ordered = sorted((value, i) for i, value in enumerate(values))
    return [value for value, _ in ordered], {i: pos for pos, (_, i) in enumerate(ordered)}


def _usuals(dts, views):
    usuals = []
    for dt in dts:
        last = bisect.bisect_right(dts, dt - timedelta(days=DEFAULT_LAG_DAYS)) - 1
        usuals.append(_median(views[last - 9:last + 1]) if last + 1 >= 10 else None)
    return usuals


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
    """Short vs non-Short groups; fall back to all posts if either has < 5."""
    short = [item for item in chrono if _is_short(item[2])]
    long_form = [item for item in chrono if not _is_short(item[2])]
    if len(short) >= 5 and len(long_form) >= 5:
        return [short, long_form]
    return [chrono]


def _group_spike(chrono, views_only):
    n = len(chrono)
    dts = [item[0] for item in chrono]
    views = [_views(item[2]) for item in chrono]
    log_views = [math.log1p(v) for v in views]
    sorted_logs, log_pos = _sorted_positions(log_views)
    ranges = _window_ranges(dts)
    min_lift = med_lift = 0.0
    for i, j in ranges:
        removed = range(i, j)
        out_med = _leave_out_median(sorted_logs, log_pos, removed)
        lifts = [log_views[k] - out_med for k in range(i, j)]
        min_lift = max(min_lift, min(lifts))
        med_lift = max(med_lift, _median(lifts))
    usuals = _usuals(dts, views)
    best_jump = 0.0
    for i, j in ranges:
        for k in range(i + 1, j):
            if usuals[k - 1] is None or usuals[k] is None:
                continue
            best_jump = max(best_jump, min(
                views[k - 1] / (usuals[k - 1] + 1.0),
                views[k] / (usuals[k] + 1.0),
            ))
    min_vpl = med_vpl = 0.0
    if not views_only:
        eng = [_engagement_total(item[2]) for item in chrono]
        engaged = [k for k in range(n) if eng[k] > 0.0]
        if len(engaged) >= 2:
            vpl_vals = [math.log((views[k] + 1.0) / (eng[k] + 1.0)) for k in engaged]
            sorted_vpl, vpl_pos = _sorted_positions(vpl_vals)
            pos_of = {k: pos for pos, k in enumerate(engaged)}
            for i, j in ranges:
                inside = [k for k in range(i, j) if k in pos_of]
                if len(inside) < 2:
                    continue
                out_med = _leave_out_median(
                    sorted_vpl, vpl_pos, [pos_of[k] for k in inside]
                )
                diffs = [vpl_vals[pos_of[k]] - out_med for k in inside]
                min_vpl = max(min_vpl, min(diffs))
                med_vpl = max(med_vpl, _median(diffs))
    return {
        "window_min_view_lift": min_lift,
        "window_median_view_lift": med_lift,
        "window_consec_jump": math.log1p(best_jump),
        "window_min_vpl_excess": float(min_vpl),
        "window_median_vpl_excess": float(med_vpl),
        "n_windows": len(ranges),
    }


def spike_score(posts, views_only=False):
    """Sustained 14-day block elevation within format groups; views-only safe."""
    chrono = _chrono(posts)
    out = {
        "spike_score": 0.0, "window_ratio": 0.0, "jump_score": 0.0,
        "log_view_excess": 0.0, "engagement_mismatch_score": 0.0,
        "window_min_view_lift": 0.0, "window_median_view_lift": 0.0,
        "window_consec_jump": 0.0, "window_min_vpl_excess": 0.0,
        "window_median_vpl_excess": 0.0, "views_only": bool(views_only),
        "n_posts": len(chrono), "n_windows": 0,
    }
    if len(chrono) < 2:
        return out
    groups = _format_groups(chrono)
    keys = SPIKE_FEATURES
    best = {key: 0.0 for key in keys}
    n_windows = 0
    for group in groups:
        if len(group) < 2:
            continue
        result = _group_spike(group, views_only)
        n_windows += result["n_windows"]
        for key in keys:
            best[key] = max(best[key], result[key])
    out.update(best)
    out.update({
        "spike_score": float(
            best["window_min_view_lift"] + best["window_median_view_lift"]
            + 0.5 * best["window_consec_jump"]
        ),
        "window_ratio": float(math.expm1(best["window_median_view_lift"])),
        "jump_score": float(best["window_consec_jump"]),
        "log_view_excess": float(best["window_median_view_lift"]),
        "engagement_mismatch_score": float(
            0.0 if views_only else max(best["window_min_vpl_excess"],
                                       best["window_median_vpl_excess"])
        ),
        "n_windows": n_windows,
    })
    return out


def deletion_score(posts):
    """Deletion signal from local gap geometry (dates only)."""
    chrono = _chrono(posts)
    n = len(chrono)
    out = {
        "deletion_score": 0.0, "max_gap_fraction": 0.0, "max_gap_vs_p90": 0.0,
        "max_gap_vs_median": 0.0, "top1_to_top2_gap_ratio": 0.0,
        "local_missing_posts": 0.0, "gap_span_x_missing": 0.0,
        "interior_max_gap_fraction": 0.0, "n_posts": n,
    }
    if n < 2:
        return out
    dts = [item[0] for item in chrono]
    gaps = [(dts[i + 1] - dts[i]).total_seconds() / DAY_SECONDS for i in range(n - 1)]
    span = max((dts[-1] - dts[0]).total_seconds() / DAY_SECONDS, 1.0)
    max_gap = max(gaps)
    p90 = float(np.percentile(np.asarray(gaps, dtype=float), 90))
    vs_med = max_gap / max(_median(gaps), 1.0)
    vs_p90 = max_gap / max(p90, 1.0)
    ordered = sorted(gaps)
    top_ratio = ordered[-1] / max(ordered[-2] if len(ordered) >= 2 else 0.0, 1.0)
    local_missing = gap_span = 0.0
    for i, gap in enumerate(gaps):
        neighbors = gaps[max(0, i - 5):i] + gaps[i + 1:min(len(gaps), i + 6)]
        local_med = _median(neighbors) if neighbors else 0.0
        missing = math.log1p(gap / max(local_med, 0.5))
        local_missing = max(local_missing, missing)
        gap_span = max(gap_span, (gap / span) * missing)
    interior = gaps[2:-2]
    interior_frac = max(interior) / span if interior else 0.0
    out.update({
        "deletion_score": float(
            math.log1p(top_ratio) + 0.5 * math.log1p(vs_med)
            + 0.3 * math.log1p(vs_p90) + local_missing + gap_span
            + 2.0 * interior_frac
        ),
        "max_gap_fraction": float(max_gap / span),
        "max_gap_vs_p90": float(vs_p90), "max_gap_vs_median": float(vs_med),
        "top1_to_top2_gap_ratio": float(top_ratio),
        "local_missing_posts": float(local_missing),
        "gap_span_x_missing": float(gap_span),
        "interior_max_gap_fraction": float(interior_frac),
    })
    return out
