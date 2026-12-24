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
from src.eval.tuning_inputs import prepare_inputs, _filter_inputs, _compact_score, _iso
from src.features.influencer_features import extract_features
from src.models.cadence_and_relevance import compute_brief_relevance, estimate_delivery_probs
from src.models.campaign_auditor import CampaignAuditorModel
from src.models.influencer_intel import InfluencerIntelModel
from src.models.spending_plan_milp import solve_spending_plan

def run_clean_benchmark(ctx, budget, domain_filter=None, methods=None):
    if methods is None:
        methods = ["most_followed", "milp_full", "milp_no_cadence", "milp_risk_neutral"]
    tuning_start = ctx["tuning_start"]
    all_posts = ctx["all_posts"]
    domains = ctx["domains"]
    creator_subs = ctx["creator_subs"]

    per_method = {m: [] for m in methods}
    per_date = []
    for t in range(5):
        d = tuning_start + timedelta(days=7 * t)
        posts_by_cid = {}
        for p in all_posts:
            if p["published_at"] < d:
                posts_by_cid.setdefault(p["channel_id"], []).append(p)
        # Filter eligible by domain.
        inputs = prepare_inputs(ctx, d, posts_by_cid)
        if domain_filter is not None:
            keep = [cid for cid in inputs["eligible"] if domains.get(cid) == domain_filter]
            # Rebuild inputs restricted? Easier filter all maps.
            inputs = _filter_inputs(inputs, keep, ctx)
        eligible = inputs["eligible"]
        # most followed baseline
        if "most_followed" in methods or "most_followed_baseline" in methods:
            key = "most_followed_baseline" if "most_followed_baseline" in methods else "most_followed"
            pass
        # We'll standardize method names externally; here use provided.
        date_results = {}
        # baseline
        if "most_followed_baseline" in methods:
            alloc = most_followed_baseline(eligible, inputs["subs"], budget=budget)
            score = evaluate_spending_plan_date(alloc, inputs["subs"], inputs["future_posts"], budget=budget)
            date_results["most_followed_baseline"] = score
            per_method["most_followed_baseline"].append(score["total_views"])
        # milp variants
        if "milp_full" in methods:
            plan = solve_spending_plan(
                eligible,
                inputs["subs"],
                inputs["usual"],
                inputs["y_pred"],
                inputs["y_low"],
                inputs["risk"],
                inputs["delivery"],
                inputs["relevance"],
                budget=budget,
                risk_aversion=0.35,
                auditor_weight=1.0,
            )
            score = evaluate_spending_plan_date(plan["allocations"], inputs["subs"], inputs["future_posts"], budget=budget)
            date_results["milp_full"] = score
            per_method["milp_full"].append(score["total_views"])
        if "milp_no_cadence" in methods:
            no_cad_delivery = {cid: (1.0, 1.0, 1.0) for cid in eligible}
            plan = solve_spending_plan(
                eligible,
                inputs["subs"],
                inputs["usual"],
                inputs["y_pred"],
                inputs["y_low"],
                inputs["risk"],
                no_cad_delivery,
                inputs["relevance"],
                budget=budget,
                risk_aversion=0.35,
                auditor_weight=1.0,
            )
            score = evaluate_spending_plan_date(plan["allocations"], inputs["subs"], inputs["future_posts"], budget=budget)
            date_results["milp_no_cadence"] = score
            per_method["milp_no_cadence"].append(score["total_views"])
        if "milp_risk_neutral" in methods:
            plan = solve_spending_plan(
                eligible,
                inputs["subs"],
                inputs["usual"],
                inputs["y_pred"],
                inputs["y_low"],
                inputs["risk"],
                inputs["delivery"],
                inputs["relevance"],
                budget=budget,
                risk_aversion=0.0,
                auditor_weight=1.0,
            )
            score = evaluate_spending_plan_date(plan["allocations"], inputs["subs"], inputs["future_posts"], budget=budget)
            date_results["milp_risk_neutral"] = score
            per_method["milp_risk_neutral"].append(score["total_views"])
        per_date.append({"date": _iso(d), "results": {k: _compact_score(v) for k, v in date_results.items()}})

    summary = {}
    baseline_views = per_method.get("most_followed_baseline", per_method.get("most_followed", []))
    baseline_mean = float(np.mean(baseline_views)) if baseline_views else 0.0
    for m in methods:
        views = per_method[m]
        mean_v = int(round(float(np.mean(views)))) if views else 0
        wins = sum(1 for a, b in zip(views, baseline_views) if a > b)
        lift = (mean_v - baseline_mean) / baseline_mean * 100.0 if baseline_mean else 0.0
        summary[m] = {
            "mean_views": mean_v,
            "views_per_lakh": None,
            "wins": int(wins),
            "lift_pct": round(float(lift), 2),
        }
    # aggregate views per lakh
    # Need total spend; recompute not stored. We'll leave None? Better compute in runner.
    return {"per_date": per_date, "summary": summary, "per_method_views": per_method}
