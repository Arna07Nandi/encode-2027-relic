"""Tuning-only fraud-stress benchmark for Agent 4 spending plan."""

import sys
from datetime import timedelta
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.constants import price_per_post
from src.eval.baselines import most_followed_baseline
from src.eval.metrics import evaluate_spending_plan_date
from src.eval.tuning_alter import make_altered_history
from src.eval.tuning_inputs import prepare_inputs, _iso, _compact_score
from src.models.spending_plan_milp import solve_spending_plan

METHODS = ("most_followed_baseline", "milp_auditor_off", "milp_auditor_on")


def _altered_metrics(allocations, altered_set, subs):
    backed = [
        cid
        for cid, posts in allocations.items()
        if posts > 0 and cid in altered_set
    ]
    spend = sum(int(allocations[cid]) * price_per_post(subs[cid]) for cid in backed)
    return {
        "altered_creators_backed": len(backed),
        "altered_spend_wasted": int(spend),
    }


def _score_plan(allocations, altered_set, inputs, altered_ids, budget):
    score = evaluate_spending_plan_date(
        allocations,
        inputs["subs"],
        inputs["future_posts"],
        altered_creator_ids=altered_ids,
        budget=budget,
    )
    out = {"total_views": int(score["total_views"])}
    out.update(_altered_metrics(allocations, altered_set, inputs["subs"]))
    return out, score["total_views"]


def run_stress_benchmark(ctx, budget=1000000):
    tuning_start = ctx["tuning_start"]
    all_posts = ctx["all_posts"]
    auditor_p90 = float(getattr(ctx["auditor"], "clean_risk_p90", 0.55))
    per_method = {m: [] for m in METHODS}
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
        altered_set = set(altered_ids)
        altered_map = {
            cid: altered_posts[cid] for cid in eligible if cid in altered_posts
        }
        altered_inputs = prepare_inputs(ctx, d, posts_by_cid, altered_map=altered_map)
        date_results = {}

        alloc = most_followed_baseline(eligible, altered_inputs["subs"], budget=budget)
        date_results["most_followed_baseline"], views = _score_plan(
            alloc, altered_set, altered_inputs, altered_ids, budget
        )
        per_method["most_followed_baseline"].append(views)

        def run_milp(method, weight):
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
                auditor_weight=weight,
                flagged=altered_inputs["flagged"],
                clean_risk_p90=auditor_p90,
            )
            date_results[method], views = _score_plan(
                plan["allocations"], altered_set, altered_inputs, altered_ids, budget
            )
            per_method[method].append(views)

        run_milp("milp_auditor_off", 0.0)
        run_milp("milp_auditor_on", 1.0)
        per_date.append({"date": _iso(d)[:10], "results": date_results})

    baseline_views = per_method["most_followed_baseline"]
    baseline_mean = float(np.mean(baseline_views))
    summary = {}
    for m in METHODS:
        views = per_method[m]
        mean_v = int(round(float(np.mean(views))))
        wins = sum(1 for a, b in zip(views, baseline_views) if a > b)
        lift = (mean_v - baseline_mean) / baseline_mean * 100.0 if baseline_mean else 0.0
        summary[m] = {
            "mean_views": mean_v,
            "total_views": int(sum(views)),
            "wins": int(wins),
            "lift_pct": round(float(lift), 2),
            "altered_creators_backed": int(
                sum(day["results"][m]["altered_creators_backed"] for day in per_date)
            ),
            "altered_spend_wasted": int(
                sum(day["results"][m]["altered_spend_wasted"] for day in per_date)
            ),
        }
    return {
        "per_date": per_date,
        "summary": summary,
        "per_method_views": per_method,
    }
