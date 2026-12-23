"""Appendix scoring metrics for EnCode 2027 ("Spend It Right").

All log-based metrics standardize on the natural logarithm (``np.log``),
not log10 or log2.
"""

import math
from collections.abc import Mapping
from datetime import datetime, timezone

import numpy as np

from src.core.constants import (
    DEFAULT_BUDGET,
    price_per_post,
    validate_spending_plan,
)
from src.data.prepare_splits import parse_dt


def _non_negative_float(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return number


def _to_utc_dt(value):
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    dt = parse_dt(value)
    if dt is None:
        raise ValueError(f"Invalid datetime value: {value!r}")
    return dt


def _as_float_array(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numbers")
    return array


def compute_target(result, usual_result) -> float:
    """Compute the log ratio target with the natural log ``np.log``.

    target = np.log((result + 1.0) / (usual_result + 1.0))
    """
    r = _non_negative_float(result, "result")
    u = _non_negative_float(usual_result, "usual_result")
    return float(np.log((r + 1.0) / (u + 1.0)))


def evaluate_influencer_intel(y_true, y_pred, y_low, y_high) -> dict:
    """Score Influencer Intel predictions (natural-log target scale).

    Returns MAE, 80% empirical coverage, coverage_in_band (0.75..0.85),
    and the mean interval width ``mean(y_high - y_low)``.
    """
    true = _as_float_array(y_true, "y_true")
    pred = _as_float_array(y_pred, "y_pred")
    low = _as_float_array(y_low, "y_low")
    high = _as_float_array(y_high, "y_high")
    if not (true.size == pred.size == low.size == high.size):
        raise ValueError("y_true, y_pred, y_low, and y_high must have the same length")
    if np.any(low > high):
        raise ValueError("y_low must be <= y_high for every post")

    mae = float(np.mean(np.abs(true - pred)))
    coverage = float(np.mean((true >= low) & (true <= high)))
    mean_width = float(np.mean(high - low))
    return {
        "n": int(true.size),
        "mae": mae,
        "coverage": coverage,
        "coverage_in_band": bool(0.75 <= coverage <= 0.85),
        "mean_interval_width": mean_width,
    }


def creator_bootstrap_ci(
    creator_ids,
    baseline_abs_errors,
    model_abs_errors,
    n_boot=1000,
    seed=42,
) -> dict:
    """Bootstrap the post-level MAE improvement by resampling creators.

    Each replicate draws the unique creators with replacement and computes
    ``mean(baseline_err) - mean(model_err)`` pooled across all posts that
    belong to the sampled creators. ``mean_improvement`` is the observed
    improvement on the original posts; the interval is the 2.5/97.5
    percentile of the replicate improvements.
    """
    ids = list(creator_ids)
    base = _as_float_array(baseline_abs_errors, "baseline_abs_errors")
    model = _as_float_array(model_abs_errors, "model_abs_errors")
    if len(ids) != base.size or base.size != model.size:
        raise ValueError("creator_ids and both abs-error sequences must have the same length")
    if np.any(base < 0) or np.any(model < 0):
        raise ValueError("Absolute errors must be >= 0")
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be an integer >= 1, got {n_boot!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    unique_ids = sorted({str(cid) for cid in ids})
    index = {cid: i for i, cid in enumerate(unique_ids)}
    n_creators = len(unique_ids)
    counts = np.zeros(n_creators, dtype=np.int64)
    base_sums = np.zeros(n_creators, dtype=float)
    model_sums = np.zeros(n_creators, dtype=float)
    for cid, b_err, m_err in zip((str(cid) for cid in ids), base, model):
        j = index[cid]
        counts[j] += 1
        base_sums[j] += float(b_err)
        model_sums[j] += float(m_err)

    mean_improvement = float(np.mean(base) - np.mean(model))
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, n_creators, size=(n_boot, n_creators))
    replicate_counts = counts[sampled].sum(axis=1).astype(float)
    replicate_base = base_sums[sampled].sum(axis=1)
    replicate_model = model_sums[sampled].sum(axis=1)
    improvements = (replicate_base - replicate_model) / replicate_counts
    ci_low, ci_high = np.percentile(improvements, [2.5, 97.5])
    ci_low = float(ci_low)
    ci_high = float(ci_high)
    return {
        "mean_improvement": mean_improvement,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "clear_win": bool(ci_low > 0),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_creators": n_creators,
        "n_posts": int(base.size),
    }


def evaluate_trend_scout_date(predicted_top10, actual_growth_by_topic) -> dict:
    """Score a Trend Scout prediction against one plan date.

    The actual fastest-growing 20% is the top ``ceil(0.20 * N)`` eligible
    topics sorted by descending actual growth, with ties broken by ascending
    topic id (string order). Predicted topics missing from the growth map
    count as misses.
    """
    if not isinstance(actual_growth_by_topic, Mapping) or not actual_growth_by_topic:
        raise ValueError("actual_growth_by_topic must be a non-empty mapping")
    if isinstance(predicted_top10, (str, bytes)):
        raise ValueError("predicted_top10 must be a sequence of topic ids, not a string")
    try:
        predicted_raw = list(predicted_top10)
    except TypeError:
        raise ValueError("predicted_top10 must be an iterable of topic ids") from None

    growth = {}
    for raw_topic, raw_value in actual_growth_by_topic.items():
        topic = str(raw_topic)
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise ValueError(f"Growth for topic {topic} must be numeric, got {raw_value!r}")
        value = float(raw_value)
        if not math.isfinite(value):
            raise ValueError(f"Growth for topic {topic} must be finite")
        if topic in growth:
            raise ValueError(f"Duplicate topic after string normalization: {topic}")
        growth[topic] = value

    n_topics = len(growth)
    top_k = (n_topics + 4) // 5  # ceil(0.20 * N) == ceil(N / 5)
    ordered = sorted(growth.items(), key=lambda item: (-item[1], item[0]))
    top_topics = [topic for topic, _ in ordered[:top_k]]
    top_set = set(top_topics)
    predicted = [str(topic) for topic in predicted_raw]
    hits = sum(1 for topic in predicted if topic in top_set)
    n_predicted = len(predicted)
    return {
        "hits": hits,
        "n_predicted": n_predicted,
        "hit_rate": (hits / n_predicted) if n_predicted else 0.0,
        "top_k": top_k,
        "n_eligible_topics": n_topics,
        "top_topics": top_topics,
    }


def _future_views_in_order(raw_posts):
    if raw_posts is None:
        return []
    if isinstance(raw_posts, (str, bytes)):
        raise ValueError("future_posts_by_creator values must be sequences of posts")
    try:
        posts = list(raw_posts)
    except TypeError:
        raise ValueError("future_posts_by_creator values must be sequences of posts") from None

    def views_of(post):
        if isinstance(post, Mapping):
            if "view_count" in post:
                raw = post["view_count"]
            elif "views" in post:
                raw = post["views"]
            else:
                raise ValueError("Future post dict must contain 'view_count' or 'views'")
        else:
            raw = post
        return _non_negative_float(raw, "views")

    has_timestamp = [isinstance(post, Mapping) and "published_at" in post for post in posts]
    if any(has_timestamp):
        if not all(has_timestamp):
            raise ValueError(
                "Either every future post or no future post must have 'published_at'"
            )
        decorated = []
        for index, post in enumerate(posts):
            dt = _to_utc_dt(post["published_at"])
            decorated.append((dt, index, views_of(post)))
        decorated.sort(key=lambda item: (item[0], item[1]))
        return [views for _, _, views in decorated]
    return [views_of(post) for post in posts]


def evaluate_spending_plan_date(
    allocations,
    creator_subs,
    future_posts_by_creator,
    altered_creator_ids=None,
    budget=DEFAULT_BUDGET,
) -> dict:
    """Score one Spending Plan for one plan date.

    ``future_posts_by_creator`` maps creator ids to the posts published in
    the next 28 days. For each backed creator the first ``k`` posts (by
    ``published_at`` when timestamps are present, otherwise in the given
    order) are summed; missing posts earn 0 while the full cost is still
    counted. Any creator in ``altered_creator_ids`` earns 0.

    Hard constraints are validated with ``validate_spending_plan``;
    ``valid`` is False when violations exist.
    """
    violations = validate_spending_plan(allocations, creator_subs, budget)
    if future_posts_by_creator is None:
        future_posts_by_creator = {}
    if not isinstance(future_posts_by_creator, Mapping):
        raise ValueError("future_posts_by_creator must be a mapping")
    altered_set = set()
    if altered_creator_ids is not None:
        if isinstance(altered_creator_ids, (str, bytes)):
            raise ValueError("altered_creator_ids must be an iterable of creator ids")
        altered_set = {str(cid) for cid in altered_creator_ids}

    total_spend = 0
    total_views = 0.0
    raw_total_views = 0.0
    per_creator = {}

    for raw_cid in sorted(allocations, key=str):
        cid = str(raw_cid)
        posts_allocated = allocations[raw_cid]
        if isinstance(posts_allocated, bool) or not isinstance(posts_allocated, int):
            continue
        if posts_allocated <= 0:
            continue
        if raw_cid not in creator_subs:
            continue
        subscribers = creator_subs[raw_cid]
        price = price_per_post(subscribers)
        spend = posts_allocated * price
        total_spend += spend
        raw_future = future_posts_by_creator.get(raw_cid)
        if raw_future is None and cid != raw_cid:
            raw_future = future_posts_by_creator.get(cid)
        views_in_order = _future_views_in_order(raw_future)
        raw_earned = float(sum(views_in_order[:posts_allocated]))
        altered = cid in altered_set
        earned = 0.0 if altered else raw_earned
        total_views += earned
        raw_total_views += raw_earned
        per_creator[cid] = {
            "allocated_posts": posts_allocated,
            "price_per_post": price,
            "spend": spend,
            "future_posts_available": len(views_in_order),
            "earned_views": earned,
            "raw_earned_views": raw_earned,
            "altered": altered,
        }

    return {
        "valid": not violations,
        "violations": violations,
        "budget": budget,
        "total_spend": total_spend,
        "remaining_budget": budget - total_spend,
        "backed_creators": len(per_creator),
        "total_views": total_views,
        "raw_total_views": raw_total_views,
        "views_per_spend": (total_views / total_spend) if total_spend > 0 else 0.0,
        "altered_creator_ids": sorted(set(per_creator) & altered_set),
        "per_creator": per_creator,
    }
