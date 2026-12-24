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
from src.eval.tuning_inputs import prepare_inputs, _iso, _compact_score
from src.eval.tuning_alter import make_altered_history
from src.features.influencer_features import extract_features
from src.models.cadence_and_relevance import compute_brief_relevance, estimate_delivery_probs
from src.models.campaign_auditor import CampaignAuditorModel
from src.models.influencer_intel import InfluencerIntelModel
from src.models.spending_plan_milp import solve_spending_plan

def run_stress_benchmark(ctx, budget=1000000):
    tuning_start = ctx["tuning_start"]
    all_posts = ctx["all_posts"]
    domains = ctx["domains"]
    methods = ["most_followed_baseline", "milp_auditor_off", "milp_auditor_on"]
    per_method = {m: [] for m in methods}
    per_date = []
    for t in range(5):
        d = tuning_start + timedelta(days=7 * t)
        seed = 2025 + t
        posts_by_cid = {}
        for p in all_posts:
            if p["published_at"] < d:
                posts_by_cid.setdefault(p["channel_id"], []).append(p)
        inputs = prepare_inputs(ctx, d, posts_by_cid)
        eligible = inputs["eligible"]
        altered_ids, altered_posts = make_altered_history(ctx, eligible, d, seed)
        # Build altered history map combined.
        altered_map = {}
        for cid in eligible:
            if cid in altered_posts:
                altered_map[cid] = altered_posts[cid]
        # Re-prepare inputs with altered history for all (non-altered use original).
        altered_inputs = prepare_inputs(ctx, d, posts_by_cid, altered_map=altered_map)
        # baseline uses altered history? Baseline doesn't use history except? most_followed doesn't. Views altered earn 0 via altered_ids.
        date_results = {}
        alloc = most_followed_baseline(eligible, altered_inputs["subs"], budget=budget)
        score = evaluate_spending_plan_date(
            alloc, altered_inputs["subs"], altered_inputs["future_posts"], altered_creator_ids=altered_ids, budget=budget
        )
        date_results["most_followed_baseline"] = score
        per_method["most_followed_baseline"].append(score["total_views"])

        # auditor off
        plan = solve_spending_plan(
            eligible,
            altered_inputs["subs"],
            altered_inputs["usual"],
            altered_inputs["y_pred"],
            altered_inputs["y_low"],
            altered_inputs["risk"],
            altered_inputs["delivery"],
            altered_inputs["relevance"],
            budget=budget,
            risk_aversion=0.35,
            auditor_weight=0.0,
        )
        score = evaluate_spending_plan_date(
            plan["allocations"], altered_inputs["subs"], altered_inputs["future_posts"], altered_creator_ids=altered_ids, budget=budget
        )
        date_results["milp_auditor_off"] = score
        per_method["milp_auditor_off"].append(score["total_views"])

        # auditor on
        plan = solve_spending_plan(
            eligible,
            altered_inputs["subs"],
            altered_inputs["usual"],
            altered_inputs["y_pred"],
            altered_inputs["y_low"],
            altered_inputs["risk"],
            altered_inputs["delivery"],
            altered_inputs["relevance"],
            budget=budget,
            risk_aversion=0.35,
            auditor_weight=1.0,
        )
        score = evaluate_spending_plan_date(
            plan["allocations"], altered_inputs["subs"], altered_inputs["future_posts"], altered_creator_ids=altered_ids, budget=budget
        )
        date_results["milp_auditor_on"] = score
        per_method["milp_auditor_on"].append(score["total_views"])

        per_date.append(
            {
                "date": _iso(d),
                "altered_count": len(altered_ids),
                "results": {k: _compact_score(v) for k, v in date_results.items()},
            }
        )

    baseline_views = per_method["most_followed_baseline"]
    baseline_mean = float(np.mean(baseline_views))
    summary = {}
    for m in methods:
        views = per_method[m]
        mean_v = int(round(float(np.mean(views))))
        wins = sum(1 for a, b in zip(views, baseline_views) if a > b)
        lift = (mean_v - baseline_mean) / baseline_mean * 100.0 if baseline_mean else 0.0
        summary[m] = {"mean_views": mean_v, "wins": int(wins), "lift_pct": round(float(lift), 2)}
    return {"per_date": per_date, "summary": summary, "per_method_views": per_method}



