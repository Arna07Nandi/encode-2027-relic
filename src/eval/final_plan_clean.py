"""Final_test spending-plan clean benchmarks (Agent 4)."""

import numpy as np

from src.eval.baselines import most_followed_baseline
from src.eval.final_common import rnd
from src.eval.final_plan_context import history_by_creator, prepare
from src.eval.metrics import evaluate_spending_plan_date
from src.eval.tuning_inputs import _filter_inputs, _iso
from src.models.spending_plan_milp import solve_spending_plan

CLEAN_METHODS = (
    "most_followed_baseline", "milp_full", "milp_no_cadence", "milp_risk_neutral",
)


def _mean_p3(inputs, allocations):
    vals = [
        float(inputs["delivery"][cid][2])
        for cid, posts in allocations.items() if posts > 0
    ]
    return float(np.mean(vals)) if vals else 0.0


def run_clean(ctx, budget, domain_filter=None):
    auditor_p90 = float(getattr(ctx["auditor"], "clean_risk_p90", 0.55))
    per_date = []
    acc = {
        m: {"views": [], "spend": [], "violations": [], "p3": []}
        for m in CLEAN_METHODS
    }
    for d in ctx["plan_dates"]:
        inputs = prepare(ctx, d, history_by_creator(ctx["all_posts"], d))
        if domain_filter is not None:
            keep = [
                cid for cid in inputs["eligible"]
                if ctx["domains"].get(cid) == domain_filter
            ]
            inputs = _filter_inputs(inputs, keep, ctx)
        eligible = inputs["eligible"]
        unseen_eligible = sum(1 for cid in eligible if cid in ctx["unseen"])
        assert unseen_eligible > 0
        date_results = {}

        def record(method, allocations):
            score = evaluate_spending_plan_date(
                allocations, inputs["subs"], inputs["future_posts"], budget=budget
            )
            p3 = _mean_p3(inputs, allocations)
            viol = int(len(score["violations"]))
            date_results[method] = [
                int(score["total_views"]), int(score["total_spend"]), viol,
            ]
            acc[method]["views"].append(float(score["total_views"]))
            acc[method]["spend"].append(float(score["total_spend"]))
            acc[method]["violations"].append(viol)
            acc[method]["p3"].append(p3)

        record(
            "most_followed_baseline",
            most_followed_baseline(eligible, inputs["subs"], budget=budget),
        )

        def run_milp(method, **overrides):
            delivery = overrides.pop("delivery", inputs["delivery"])
            plan = solve_spending_plan(
                eligible, inputs["subs"], inputs["usual"], inputs["y_pred"],
                inputs["y_low"], inputs["risk"], delivery, inputs["relevance"],
                budget=budget, auditor_weight=1.0, flagged=inputs["flagged"],
                clean_risk_p90=auditor_p90, **overrides,
            )
            record(method, plan["allocations"])

        run_milp("milp_full", risk_aversion=0.35)
        run_milp(
            "milp_no_cadence", risk_aversion=0.35,
            delivery={cid: (1.0, 1.0, 1.0) for cid in eligible},
        )
        run_milp("milp_risk_neutral", risk_aversion=0.0)
        entry = {"date": _iso(d)[:10], "results": date_results}
        if domain_filter is None:
            entry["eligible"] = len(eligible)
            entry["unseen_eligible"] = unseen_eligible
        per_date.append(entry)

    base_views = acc["most_followed_baseline"]["views"]
    base_mean = float(np.mean(base_views))
    summary = {}
    for method in CLEAN_METHODS:
        item = acc[method]
        mean_views = float(np.mean(item["views"]))
        summary[method] = {
            "mean_views": int(round(mean_views)),
            "wins": int(sum(
                1 for a, b in zip(item["views"], base_views) if a > b
            )),
            "total_spend": int(sum(item["spend"])),
            "violations": int(sum(item["violations"])),
            "mean_backed_p3": rnd(float(np.mean(item["p3"]))),
            "lift_pct": rnd(
                100.0 * (mean_views - base_mean) / base_mean if base_mean else 0.0, 2
            ),
        }
    return {
        "fields": ["views", "spend", "violations"],
        "per_date": per_date, "summary": summary,
    }
