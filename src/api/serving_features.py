"""Leak-free feature assembly helpers for the serving orchestrator."""

import bisect
import math
from datetime import datetime, timedelta, timezone

import numpy as np

from src.core.constants import (
    MEGA_SUBSCRIBER_THRESHOLD,
    price_per_post,
    validate_spending_plan,
)
from src.api.serving_relevance import compute_relevance  # noqa: F401
from src.features.influencer_features import build_history_index, extract_features
from src.models.cadence_and_relevance import estimate_delivery_probs


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def history_before(posts, times, plan_dt):
    return posts[:bisect.bisect_left(times, plan_dt)]


def eligible_creators(times_by_cid, plan_dt, min_posts=3):
    start = plan_dt - timedelta(days=28)
    out = []
    for cid, times in times_by_cid.items():
        lo = bisect.bisect_left(times, start)
        hi = bisect.bisect_left(times, plan_dt)
        if hi - lo >= min_posts:
            out.append(cid)
    return sorted(out)


def _median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    return 0.5 * (ordered[(n - 1) // 2] + ordered[n // 2])


def _usual_from_meta(meta, history, plan_dt):
    if meta.get("usual_result") is not None:
        return float(meta["usual_result"])
    allowed = [
        float(p["view_count"]) for p in history
        if p["published_at"] <= plan_dt - timedelta(days=7)
    ]
    return _median(allowed[-10:]) if allowed else 0.0


def plan_predictions(model, history, plan_dt, eligible, subs):
    rows = [
        {
            "video_id": f"{cid}_plan",
            "channel_id": cid,
            "published_at": iso(plan_dt),
            "title": "",
            "description": "",
            "tags": "",
            "category_id": "",
            "duration": "",
            "view_count": 0.0,
        }
        for cid in eligible
    ]
    history_index = build_history_index(history_by_creator=history)
    bundle = extract_features(
        rows, history_by_creator=history, mode="plan", history_index=history_index
    )
    meta = bundle["meta"]
    X = np.asarray(bundle["X"], dtype=float)
    n_allowed = np.asarray([row["n_allowed"] for row in meta], dtype=float)
    vol = np.asarray([row["volatility_ratio"] for row in meta], dtype=float)
    y_pred, y_low, y_high = model.predict(X, n_allowed=n_allowed, volatility_ratio=vol)
    usual_map, delivery_map, basis = {}, {}, {}
    for i, cid in enumerate(eligible):
        usual_map[cid] = _usual_from_meta(meta[i], history[cid], plan_dt)
        dates = [p["published_at"] for p in history[cid] if p["published_at"] < plan_dt]
        delivery_map[cid] = [float(v) for v in estimate_delivery_probs(dates, plan_dt)]
        basis[cid] = {
            "n_allowed": int(meta[i]["n_allowed"]),
            "volatility_ratio": float(meta[i]["volatility_ratio"]),
        }
    return {
        "usual": usual_map,
        "y_pred": {cid: float(y_pred[i]) for i, cid in enumerate(eligible)},
        "y_low": {cid: float(y_low[i]) for i, cid in enumerate(eligible)},
        "y_high": {cid: float(y_high[i]) for i, cid in enumerate(eligible)},
        "delivery": delivery_map,
        "basis": basis,
    }


def score_baseline(allocations, subs, budget):
    total_spend, backed, mega = 0, 0, 0
    for cid, posts in allocations.items():
        if posts <= 0:
            continue
        price = int(price_per_post(int(subs[cid])))
        total_spend += int(posts) * price
        backed += 1
        if int(subs[cid]) >= MEGA_SUBSCRIBER_THRESHOLD:
            mega += 1
    subs_map = {cid: int(value) for cid, value in subs.items()}
    violations = validate_spending_plan(allocations, subs_map, budget=budget)
    return {
        "allocations": dict(allocations),
        "total_spend": int(total_spend),
        "backed_creators": int(backed),
        "mega_creators": int(mega),
        "violations": violations,
        "n_violations": len(violations),
    }


def _safe_exp(value):
    return float(math.exp(max(-20.0, min(20.0, float(value)))))


def predict_single(model, text_vectorizer, history, plan_dt, cid, mode, post=None):
    row = {
        "video_id": "api_target",
        "channel_id": cid,
        "published_at": iso(plan_dt),
        "title": "",
        "description": "",
        "tags": "",
        "category_id": "",
        "duration": "",
        "view_count": 0.0,
    }
    if mode == "post":
        if not isinstance(post, dict):
            raise ValueError("post payload is required for post mode")
        for key in ("title", "description", "tags", "category_id", "duration"):
            value = post.get(key, "")
            row[key] = "" if value is None else value
    history_index = build_history_index(history_by_creator={cid: history})
    bundle = extract_features(
        [row],
        history_by_creator={cid: history},
        mode=mode,
        text_vectorizer=(text_vectorizer if mode == "post" else None),
        history_index=history_index,
    )
    meta = bundle["meta"][0]
    X = np.asarray(bundle["X"], dtype=float)
    y_pred, y_low, y_high = model.predict(
        X,
        n_allowed=[float(meta["n_allowed"])],
        volatility_ratio=[float(meta["volatility_ratio"])],
    )
    median_lift = float(y_pred[0])
    low = float(y_low[0])
    high = float(y_high[0])
    return {
        "median_lift": median_lift,
        "cqr_80_low": low,
        "cqr_80_high": high,
        "median_lift_multiplier": _safe_exp(median_lift),
        "cqr_80_low_multiplier": _safe_exp(low),
        "cqr_80_high_multiplier": _safe_exp(high),
        "usual_result_baseline": _usual_from_meta(meta, history, plan_dt),
        "n_allowed_priors": int(meta["n_allowed"]),
        "volatility_ratio": float(meta["volatility_ratio"]),
    }
