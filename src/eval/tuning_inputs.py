"""Tuning-only helpers for Agent 4 spending-plan benchmark."""

import copy
import json
import math
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.constants import price_per_post
from src.data.prepare_splits import parse_dt
from src.eval.baselines import (
    _apply_deletion,
    _apply_spike,
    _apply_topic_swap,
    generate_auditor_draws,
    most_followed_baseline,
)
from src.eval.metrics import evaluate_spending_plan_date
from src.eval.tuning_scope import load_seen_posts_before
from src.features.influencer_features import extract_features
from src.models.cadence_and_relevance import compute_brief_relevance, estimate_delivery_probs
from src.models.campaign_auditor import CampaignAuditorModel
from src.models.influencer_intel import InfluencerIntelModel
from src.models.spending_plan_milp import solve_spending_plan

def eligible_ids(posts_by_cid, d):
    out = []
    for cid, posts in posts_by_cid.items():
        count = sum(1 for p in posts if d - timedelta(days=28) <= p["published_at"] < d)
        if count >= 3:
            out.append(cid)
    return sorted(out)




def _median_or_zero(values):
    if not values:
        return 0.0
    return float(np.median(values))




def prepare_inputs(ctx, d, posts_by_cid_before, brief_text=None, altered_map=None):
    cache = ctx.get("_inputs_cache")
    if cache is not None and brief_text is None and altered_map is None and d in cache:
        return cache[d]
    eligible = eligible_ids(posts_by_cid_before, d)
    subs = ctx["creator_subs"]
    model = ctx["model"]
    auditor = ctx["auditor"]
    domains = ctx["domains"]

    # Apply alterations to a copy if provided.
    history_for_model = {}
    for cid in eligible:
        base_posts = [p for p in posts_by_cid_before.get(cid, [])]
        if altered_map and cid in altered_map:
            history_for_model[cid] = altered_map[cid]
        else:
            history_for_model[cid] = base_posts

    # Auditor risk.
    auditor_input = {cid: history_for_model[cid] for cid in eligible}
    scored = auditor.score_draw(auditor_input)

    # Relevance.
    if brief_text is None:
        relevance_map = {cid: 1.0 for cid in eligible}
    else:
        relevance_map = compute_brief_relevance(
            {cid: history_for_model[cid] for cid in eligible}, brief_text=brief_text
        )

    # Model predictions batched.
    dummy_rows = []
    for cid in eligible:
        dummy_rows.append(
            {
                "video_id": f"{cid}_plan",
                "channel_id": cid,
                "published_at": _iso(d),
                "title": "",
                "description": "",
                "tags": "",
                "category_id": "",
                "duration": "",
                "view_count": 0.0,
            }
        )
    history_index = None
    from src.features.influencer_features import build_history_index

    history_index = build_history_index(history_by_creator=history_for_model)
    bundle = extract_features(dummy_rows, history_by_creator=history_for_model, mode="plan", history_index=history_index)
    meta_list = bundle["meta"]
    X = np.asarray(bundle["X"], dtype=float)
    n_allowed = np.asarray([m["n_allowed"] for m in meta_list], dtype=float)
    vol = np.asarray([m["volatility_ratio"] for m in meta_list], dtype=float)
    y_pred_all, y_low_all, _ = model.predict(X, n_allowed=n_allowed, volatility_ratio=vol)

    usual_map = {}
    y_pred_map = {}
    y_low_map = {}
    risk_map = {}
    flags_map = {}
    delivery_map = {}
    for i, cid in enumerate(eligible):
        meta = meta_list[i]
        allowed_posts = [p for p in history_for_model[cid] if p["published_at"] <= d - timedelta(days=7)]
        allowed_views = [float(p["view_count"]) for p in allowed_posts]
        if meta.get("usual_result") is not None:
            usual = float(meta["usual_result"])
            yp = float(y_pred_all[i])
            yl = float(y_low_all[i])
        else:
            usual = _median_or_zero(allowed_views[-10:]) if allowed_views else 0.0
            if len(allowed_views) >= 10:
                usual = float(np.median(allowed_views[-10:]))
            else:
                usual = _median_or_zero(allowed_views)
            yp = 0.0
            yl = -1.39
        usual_map[cid] = usual
        y_pred_map[cid] = yp
        y_low_map[cid] = yl
        risk_map[cid] = float(scored[cid]["risk_score"])
        flags_map[cid] = bool(scored[cid].get("flagged", False))
        delivery_map[cid] = estimate_delivery_probs(
            [p["published_at"] for p in history_for_model[cid]], d
        )

    future_posts = {}
    for cid in eligible:
        future_posts[cid] = [
            p for p in ctx["all_posts"] if p["channel_id"] == cid and d <= p["published_at"] < d + timedelta(days=28)
        ]

    result = {
        "eligible": eligible,
        "subs": {cid: int(subs.get(cid, 0)) for cid in eligible},
        "usual": usual_map,
        "y_pred": y_pred_map,
        "y_low": y_low_map,
        "risk": risk_map,
        "flagged": flags_map,
        "delivery": delivery_map,
        "relevance": relevance_map,
        "future_posts": future_posts,
    }
    if cache is not None and brief_text is None and altered_map is None:
        cache[d] = result
    return result




def _iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def _filter_inputs(inputs, keep, ctx):
    inputs = dict(inputs)
    keep_set = set(keep)
    new_eligible = [cid for cid in inputs["eligible"] if cid in keep_set]
    inputs["eligible"] = new_eligible
    inputs["subs"] = {cid: inputs["subs"][cid] for cid in new_eligible}
    inputs["usual"] = {cid: inputs["usual"][cid] for cid in new_eligible}
    inputs["y_pred"] = {cid: inputs["y_pred"][cid] for cid in new_eligible}
    inputs["y_low"] = {cid: inputs["y_low"][cid] for cid in new_eligible}
    inputs["risk"] = {cid: inputs["risk"][cid] for cid in new_eligible}
    inputs["flagged"] = {cid: inputs["flagged"][cid] for cid in new_eligible}
    inputs["delivery"] = {cid: inputs["delivery"][cid] for cid in new_eligible}
    inputs["relevance"] = {cid: inputs["relevance"][cid] for cid in new_eligible}
    inputs["future_posts"] = {cid: inputs["future_posts"][cid] for cid in new_eligible}
    return inputs




def _compact_score(score):
    return {
        "total_views": int(score["total_views"]),
        "total_spend": int(score["total_spend"]),
    }



