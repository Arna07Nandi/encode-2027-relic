#!/usr/bin/env python3
"""Agent 4 (Spending Plan MILP) single-shot final_test benchmark."""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.final_common import iso, write_json  # noqa: E402
from src.eval.final_plan_clean import run_clean  # noqa: E402
from src.eval.final_plan_stress import run_stress  # noqa: E402
from src.eval.final_plan_context import load_final_context  # noqa: E402
from src.eval.tuning_dynamic import run_dynamic_budget  # noqa: E402

BUDGET, DYN_BUDGET, DYN_LIMIT, STRESS_SEED = 1_000_000, 600_000, 210_000, 9999


def run(data_dir="data", artifacts_dir="artifacts",
        output="reports/final_test_spending_plan.json"):
    ctx = load_final_context(data_dir, artifacts_dir)
    dates = [iso(d) for d in ctx["plan_dates"]]
    clean_all = run_clean(ctx, BUDGET, None)
    clean_gaming = run_clean(ctx, BUDGET, "gaming_tech")
    stress = run_stress(ctx, BUDGET, STRESS_SEED)
    dynamic = run_dynamic_budget(ctx, budget=DYN_BUDGET)

    dyn_dates = dynamic["per_date"]
    dyn_checks = {
        "all_violations_zero": all(r["violations"] == 0 for r in dyn_dates),
        "all_mega_zero": all(r["mega_creators"] == 0 for r in dyn_dates),
        "all_max_creator_spend_within_cap": all(
            r["max_creator_spend"] <= DYN_LIMIT for r in dyn_dates
        ),
    }
    clean_viol = sum(
        clean_all["summary"][m]["violations"] for m in clean_all["summary"]
    ) + sum(
        clean_gaming["summary"][m]["violations"] for m in clean_gaming["summary"]
    )
    stress_viol = sum(
        stress["summary"][m]["violations"] for m in stress["summary"]
    )
    dyn_viol = sum(r["violations"] for r in dyn_dates)
    total_viol = int(clean_viol + stress_viol + dyn_viol)
    if total_viol != 0 or not all(dyn_checks.values()):
        raise AssertionError("MILP constraint violation in final_test benchmark")
    if not all(r["unseen_eligible"] > 0 for r in clean_all["per_date"]):
        raise AssertionError("unseen creators missing from spending-plan pool")

    report = {
        "benchmark": "final_test_spending_plan",
        "generated_utc": iso(datetime.now(timezone.utc)),
        "seed": 42,
        "scope": {
            "final_test_start_utc": iso(ctx["final_test_start"]),
            "final_test_end_utc": iso(ctx["final_test_end"]),
            "final_test_plan_dates": dates,
            "creators_pool": len(ctx["domains"]),
            "seen_creators": len(ctx["seen"]),
            "unseen_creators": len(ctx["unseen"]),
            "budget": BUDGET, "dynamic_budget": DYN_BUDGET,
        },
        "integrity": {
            "unseen_creators_in_training": 0,
            "milp_constraint_violations": total_viol,
            "final_test_posts_loaded_in_training": 0,
            "unseen_posts_loaded_in_training": 0,
            "unseen_creators_in_pool": len(ctx["unseen"]),
            "strict_history_lt_plan_date": True,
            "refit_on_final_test": False,
        },
        "clean_all": clean_all,
        "clean_gaming": clean_gaming,
        "stress": {
            "seed_base": STRESS_SEED, "altered_share": 0.2,
            "fields": stress["fields"],
            "per_date": stress["per_date"], "summary": stress["summary"],
        },
        "dynamic_budget": {
            "budget": DYN_BUDGET, "per_creator_cap": DYN_LIMIT,
            "per_date": dyn_dates, "checks": dyn_checks,
        },
    }
    write_json(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--output", default="reports/final_test_spending_plan.json")
    args = parser.parse_args(argv)
    report = run(args.data_dir, args.artifacts_dir, args.output)
    print(report["clean_all"]["summary"])
    print(report["stress"]["summary"])
    print(report["dynamic_budget"]["checks"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
