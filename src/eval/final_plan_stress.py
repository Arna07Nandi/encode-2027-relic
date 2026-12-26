"""Final_test spending-plan fraud-stress benchmark (Agent 4)."""

import numpy as np

from src.core.constants import price_per_post
from src.eval.baselines import most_followed_baseline
from src.eval.final_common import rnd
from src.eval.final_plan_context import history_by_creator, prepare
from src.eval.metrics import evaluate_spending_plan_date
from src.eval.tuning_alter import make_altered_history
from src.eval.tuning_inputs import _iso
from src.models.spending_plan_milp import solve_spending_plan

STRESS_METHODS = ("most_followed_baseline", "milp_auditor_off", "milp_auditor_on")


def run_stress(ctx, budget=1_000_000, seed_base=9999):
    auditor_p90 = float(getattr(ctx["auditor"], "clean_risk_p90", 0.55))
    per_date = []
    acc = {
        m: {"views": [], "backed": [], "wasted": [], "violations": []}
        for m in STRESS_METHODS
    }
    for t, d in enumerate(ctx["plan_dates"]):
        posts_by_cid = history_by_creator(ctx["all_posts"], d)
        inputs = prepare(ctx, d, posts_by_cid)
        eligible = inputs["eligible"]
        altered_ids, altered_posts = make_altered_history(
            ctx, eligible, d, seed_base + t
        )
        altered_set = set(altered_ids)
        altered_map = {
            cid: altered_posts[cid] for cid in eligible if cid in altered_posts
        }
        altered_inputs = prepare(ctx, d, posts_by_cid, altered_map=altered_map)
        date_results = {}

        def record(method, allocations):
            score = evaluate_spending_plan_date(
                allocations, altered_inputs["subs"], altered_inputs["future_posts"],
                altered_creator_ids=altered_ids, budget=budget,
            )
            backed = [
                cid for cid, posts in allocations.items()
                if posts > 0 and cid in altered_set
            ]
            wasted = int(sum(
                int(allocations[cid]) * price_per_post(altered_inputs["subs"][cid])
                for cid in backed
            ))
            viol = int(len(score["violations"]))
            date_results[method] = [
                int(score["total_views"]), len(backed), wasted, viol,
            ]
            acc[method]["views"].append(float(score["total_views"]))
            acc[method]["backed"].append(len(backed))
            acc[method]["wasted"].append(wasted)
            acc[method]["violations"].append(viol)

        record(
            "most_followed_baseline",
            most_followed_baseline(eligible, altered_inputs["subs"], budget=budget),
        )

        def run_milp(method, weight):
            plan = solve_spending_plan(
                eligible, altered_inputs["subs"], altered_inputs["usual"],
                altered_inputs["y_pred"], altered_inputs["y_low"],
                altered_inputs["risk"], altered_inputs["delivery"],
                altered_inputs["relevance"], budget=budget, risk_aversion=0.35,
                auditor_weight=weight, flagged=altered_inputs["flagged"],
                clean_risk_p90=auditor_p90,
            )
            record(method, plan["allocations"])

        run_milp("milp_auditor_off", 0.0)
        run_milp("milp_auditor_on", 1.0)
        per_date.append({
            "date": _iso(d)[:10], "eligible": len(eligible),
            "altered_creators": len(altered_ids),
            "altered_unseen": sum(1 for cid in altered_ids if cid in ctx["unseen"]),
            "results": date_results,
        })
    base_views = acc["most_followed_baseline"]["views"]
    base_mean = float(np.mean(base_views))
    summary = {}
    for method in STRESS_METHODS:
        item = acc[method]
        mean_views = float(np.mean(item["views"]))
        summary[method] = {
            "mean_views": int(round(mean_views)),
            "wins": int(sum(
                1 for a, b in zip(item["views"], base_views) if a > b
            )),
            "lift_pct": rnd(
                100.0 * (mean_views - base_mean) / base_mean if base_mean else 0.0, 2
            ),
            "altered_creators_backed": int(sum(item["backed"])),
            "altered_spend_wasted": int(sum(item["wasted"])),
            "violations": int(sum(item["violations"])),
        }
    return {
        "fields": [
            "views", "altered_creators_backed", "altered_spend_wasted", "violations",
        ],
        "per_date": per_date, "summary": summary,
    }
