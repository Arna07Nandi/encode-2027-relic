"""Final_test spending-plan context using frozen artifacts on all 426 creators."""

from datetime import timedelta
from pathlib import Path

from src.data.prepare_splits import parse_dt
from src.eval.final_common import load_all_posts, load_creator_info, load_splits
from src.eval.tuning_inputs import prepare_inputs as _prepare_seen
from src.pipeline.artifact_store import (
    CAMPAIGN_AUDITOR, INFLUENCER_PLAN, load_joblib, load_manifest, unwrap_influencer,
)


def load_final_context(data_dir="data", artifacts_dir="artifacts"):
    data_dir, artifacts_dir = Path(data_dir), Path(artifacts_dir)
    splits = load_splits(data_dir)
    stamps = splits["split_timestamps"]
    tuning_end = parse_dt(stamps["tuning_end_utc"])
    final_end = parse_dt(stamps["final_test_end_utc"])
    all_posts = load_all_posts(data_dir, end=final_end + timedelta(seconds=1))
    cinfo = load_creator_info(data_dir)
    unseen = {str(cid).strip() for cid in splits.get("unseen_creator_ids", [])}
    seen = set(cinfo) - unseen
    if len(cinfo) != 426 or len(seen) != 383 or len(unseen) != 43:
        raise AssertionError("unexpected creator pool")
    manifest = load_manifest(artifacts_dir)
    scope = manifest.get("scope", {})
    if scope.get("final_test_posts_loaded") != 0 or scope.get("unseen_posts_loaded") != 0:
        raise AssertionError("artifact manifest violates seen-only training scope")
    if scope.get("unseen_creators_excluded") != 43:
        raise AssertionError("artifact manifest unseen creator count mismatch")
    model, _ = unwrap_influencer(load_joblib(artifacts_dir / INFLUENCER_PLAN))
    if model.metadata.get("mode") != "plan":
        raise AssertionError("frozen plan artifact must be plan mode")
    auditor = load_joblib(artifacts_dir / CAMPAIGN_AUDITOR)
    plan_dates = []
    d = tuning_end
    while d + timedelta(days=28) <= final_end:
        plan_dates.append(d)
        d += timedelta(days=7)
    if len(plan_dates) != 5:
        raise AssertionError("expected 5 valid final_test plan dates")
    future_pool = [p for p in all_posts if p["published_at"] >= plan_dates[0]]
    return {
        "data_dir": data_dir, "artifacts_dir": artifacts_dir, "splits": splits,
        "tuning_start": tuning_end, "final_test_start": tuning_end,
        "final_test_end": final_end, "plan_dates": plan_dates,
        "all_posts": all_posts, "future_pool": future_pool,
        "seen": seen, "unseen": unseen,
        "domains": {cid: info["domain"] for cid, info in cinfo.items()},
        "creator_subs": {
            cid: int(info["subscriber_count"]) for cid, info in cinfo.items()
        },
        "model": model, "auditor": auditor, "_inputs_cache": {},
    }


def history_by_creator(all_posts, d):
    out = {}
    for post in all_posts:
        if post["published_at"] < d:
            out.setdefault(post["channel_id"], []).append(post)
    return out


def prepare(ctx, d, posts_by_cid, altered_map=None):
    """Delegate to tuning_inputs.prepare_inputs with only final_test future posts."""
    view = dict(ctx)
    view["all_posts"] = ctx["future_pool"]
    return _prepare_seen(view, d, posts_by_cid, altered_map=altered_map)
