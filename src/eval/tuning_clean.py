"""Tuning-only clean benchmark for Agent 4 spending plan."""

import sys
from datetime import timedelta
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.baselines import most_followed_baseline
from src.eval.metrics import evaluate_spending_plan_date
from src.eval.tuning_inputs import prepare_inputs, _filter_inputs, _compact_score, _iso
from src.models.cadence_and_relevance import cadence_lambda
from src.models.spending_plan_milp import solve_spending_plan


def run_clean_benchmark(ctx, budget, domain_filter=None, methods=None):
    if methods is None:
        methods = ["most_followed", "milp_full", "milp_no_cadence", "milp_risk_neutral"]
    tuning_start = ctx["tuning_start"]
    all_posts = ctx["all_posts"]
    domains = ctx["domains"]
    auditor_p90 = float(getattr(ctx["auditor"], "clean_risk_p90", 0.55))
    per_method = {m: [] for m in methods}
    backed_stats = {m: {"p3": [], "lam": []} for m in methods}
    per_date = []
    for t in range(5):
        d = tuning_start + timedelta(days=7 * t)
        posts_by_cid = {}
        for p in all_posts:
            if p["published_at"] < d:
                posts_by_cid.setdefault(p["channel_id"], []).append(p)
        inputs = prepare_inputs(ctx, d, posts_by_cid)
        if domain_filter is not None:
            keep = [cid for cid in inputs["eligible"] if domains.get(cid) == domain_filter]
            inputs = _filter_inputs(inputs, keep, ctx)
        eligible = inputs["eligible"]
        date_results = {}

        def record(method, allocations):
            for cid, posts in allocations.items():
                if posts <= 0:
                    continue
                backed_stats[method]["p3"].append(float(inputs["delivery"][cid][2]))
                dates = [p["published_at"] for p in posts_by_cid.get(cid, [])]
                backed_stats[method]["lam"].append(float(cadence_lambda(dates, d)))

        def run(method, **overrides):
            delivery = overrides.pop("delivery", inputs["delivery"])
            plan = solve_spending_plan(
                eligible, inputs["subs"], inputs["usual"], inputs["y_pred"],
                inputs["y_low"], inputs["risk"], delivery, inputs["relevance"],
                budget=budget, auditor_weight=1.0,
                flagged=inputs["flagged"], clean_risk_p90=auditor_p90,
                **overrides,
            )
            score = evaluate_spending_plan_date(
                plan["allocations"], inputs["subs"], inputs["future_posts"], budget=budget
            )
            date_results[method] = score
            per_method[method].append(score["total_views"])
            record(method, plan["allocations"])

        if "most_followed_baseline" in methods:
            alloc = most_followed_baseline(eligible, inputs["subs"], budget=budget)
            score = evaluate_spending_plan_date(
                alloc, inputs["subs"], inputs["future_posts"], budget=budget
            )
            date_results["most_followed_baseline"] = score
            per_method["most_followed_baseline"].append(score["total_views"])
            record("most_followed_baseline", alloc)
        if "milp_full" in methods:
            run("milp_full", risk_aversion=0.35)
        if "milp_no_cadence" in methods:
            run(
                "milp_no_cadence",
                risk_aversion=0.35,
                delivery={cid: (1.0, 1.0, 1.0) for cid in eligible},
            )
        if "milp_risk_neutral" in methods:
            run("milp_risk_neutral", risk_aversion=0.0)
        per_date.append(
            {
                "date": _iso(d)[:10],
                "results": {k: _compact_score(v) for k, v in date_results.items()},
            }
        )

    summary = {}
    baseline_views = per_method.get(
        "most_followed_baseline", per_method.get("most_followed", [])
    )
    baseline_mean = float(np.mean(baseline_views)) if baseline_views else 0.0
    for m in methods:
        views = per_method[m]
        mean_v = int(round(float(np.mean(views)))) if views else 0
        wins = sum(1 for a, b in zip(views, baseline_views) if a > b)
        lift = (mean_v - baseline_mean) / baseline_mean * 100.0 if baseline_mean else 0.0
        stats = backed_stats[m]
        summary[m] = {
            "mean_views": mean_v,
            "wins": int(wins),
            "mean_backed_p3": round(float(np.mean(stats["p3"])), 4)
            if stats["p3"]
            else 0.0,
            "mean_backed_lam": round(float(np.mean(stats["lam"])), 4)
            if stats["lam"]
            else 0.0,
        }
    return {"per_date": per_date, "summary": summary, "per_method_views": per_method}
