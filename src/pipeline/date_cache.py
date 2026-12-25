"""Precompute per-plan-date Trend Scout and Campaign Auditor caches."""

import bisect
import multiprocessing
import os
from datetime import timedelta
from pathlib import Path

from src.eval.tuning_scope import iso
from src.models.auditor_evidence import build_auditor_evidence
from src.pipeline.artifact_store import (
    CAMPAIGN_AUDITOR,
    DATE_CACHE,
    TREND_SCOUT,
    load_joblib,
    save_joblib,
)

_CACHE_STATE = {}


def _history(posts, times, plan_dt):
    return posts[:bisect.bisect_left(times, plan_dt)]


def _eligible(times_by_cid, plan_dt, min_posts=3):
    start = plan_dt - timedelta(days=28)
    out = []
    for cid, times in times_by_cid.items():
        if bisect.bisect_left(times, plan_dt) - bisect.bisect_left(times, start) >= min_posts:
            out.append(cid)
    return sorted(out)


def _trend_entry(trend_model, plan_dt, posts_by_cid, times_by_cid):
    before = []
    for cid in sorted(times_by_cid):
        before.extend(_history(posts_by_cid[cid], times_by_cid[cid], plan_dt))
    pred = trend_model.predict_growth(plan_dt, before)
    ordered = sorted(
        pred["predicted_log_growth"].items(), key=lambda item: (-item[1], item[0])
    )[:10]
    topics = []
    for token, log_growth in ordered:
        counts = pred["counts"].get(token, {})
        topics.append({
            "topic": token,
            "predicted_log_growth": float(log_growth),
            "predicted_growth": float(pred["predicted_growth"][token]),
            "prev_4w": int(counts.get("prev_4w", 0)),
            "prev_8w_to_4w": int(counts.get("prev_8w_to_4w", 0)),
        })
    return {
        "plan_date": iso(plan_dt),
        "n_eligible_topics": len(pred["eligible_topics"]),
        "top_topics": topics,
    }


def _audit_entry(auditor, eligible, history, clean_risk_p90):
    raw = auditor._raw_features(history)
    scored = auditor.score_raw(raw)
    evidence = {}
    vectorizer = getattr(auditor, "vectorizers_", None)
    for cid, item in scored.items():
        if item.get("flagged") or float(item["risk_score"]) >= clean_risk_p90:
            raw_ts = raw.get(cid, {}).get("topic_swap", {})
            evidence[cid] = build_auditor_evidence(
                history.get(cid, []), item, item.get("head_probabilities"),
                vectorizer=vectorizer, cos_dist=raw_ts.get("tfidf_cosine_distance"),
            )
    return {
        "scored": scored,
        "evidence": evidence,
        "clean_risk_p90": float(clean_risk_p90),
    }


def _build_date(plan_dt):
    state = _CACHE_STATE
    posts_by_cid, times_by_cid = state["posts_by_cid"], state["times_by_cid"]
    eligible = _eligible(times_by_cid, plan_dt)
    history = {
        cid: _history(posts_by_cid[cid], times_by_cid[cid], plan_dt)
        for cid in eligible
    }
    return {
        "trend": _trend_entry(state["trend_model"], plan_dt, posts_by_cid, times_by_cid),
        "auditor": _audit_entry(
            state["auditor"], eligible, history, state["clean_risk_p90"]
        ),
    }


def _worker(dates, queue):
    try:
        queue.put(("ok", {iso(dt): _build_date(dt) for dt in dates}))
    except Exception as exc:  # pragma: no cover - surfaced to parent
        queue.put(("error", repr(exc)))


def _parallel_build(plan_dates):
    workers = min(os.cpu_count() or 1, len(plan_dates))
    ctx = multiprocessing.get_context("fork")
    batches = [plan_dates[i::workers] for i in range(workers)]
    queues = [ctx.Queue() for _ in batches]
    procs = [
        ctx.Process(target=_worker, args=(batch, queue))
        for batch, queue in zip(batches, queues)
    ]
    for proc in procs:
        proc.start()
    results = [queue.get(timeout=420) for queue in queues]
    for proc in procs:
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"Date-cache worker failed with exit code {proc.exitcode}")
    merged = {}
    for status, payload in results:
        if status != "ok":
            raise RuntimeError(f"Date-cache worker failed: {payload}")
        merged.update(payload)
    return merged


def build_and_save_date_cache(
    artifacts_dir, all_posts, plan_dates, trend_model=None, auditor=None, use_parallel=True
):
    """Build and save clean Trend Scout + Campaign Auditor cache per date."""
    artifacts_dir = Path(artifacts_dir)
    if trend_model is None:
        trend_model = load_joblib(artifacts_dir / TREND_SCOUT)
    if auditor is None:
        auditor = load_joblib(artifacts_dir / CAMPAIGN_AUDITOR)
    ordered = sorted(
        all_posts, key=lambda p: (p["published_at"], p["video_id"], p["channel_id"])
    )
    posts_by_cid = {}
    for post in ordered:
        posts_by_cid.setdefault(post["channel_id"], []).append(post)
    times_by_cid = {
        cid: [post["published_at"] for post in posts]
        for cid, posts in posts_by_cid.items()
    }
    global _CACHE_STATE
    _CACHE_STATE = {
        "trend_model": trend_model,
        "auditor": auditor,
        "posts_by_cid": posts_by_cid,
        "times_by_cid": times_by_cid,
        "clean_risk_p90": float(getattr(auditor, "clean_risk_p90", 0.55)),
    }
    can_fork = "fork" in multiprocessing.get_all_start_methods()
    can_parallel = (
        use_parallel
        and can_fork
        and len(plan_dates) > 1
        and len(all_posts) >= 2000
        and os.environ.get("ENCORE_SEQUENTIAL") != "1"
        and (os.cpu_count() or 1) >= 2
    )
    cache = _parallel_build(plan_dates) if can_parallel else None
    if cache is None:
        cache = {iso(dt): _build_date(dt) for dt in plan_dates}
    save_joblib(artifacts_dir / DATE_CACHE, cache)
    return {
        "file": DATE_CACHE,
        "n_dates": len(cache),
        "eligible_by_date": {
            key: len(entry["auditor"]["scored"]) for key, entry in cache.items()
        },
    }
