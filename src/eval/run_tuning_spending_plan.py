#!/usr/bin/env python3
"""Tuning-only Agent 4 spending-plan benchmark."""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.tuning_plan_helpers import (
    load_context,
    run_clean_benchmark,
    run_dynamic_budget,
    run_stress_benchmark,
)


def _views_per_lakh(per_method, spend_by_method=None):
    # Fallback: compute from stored compact scores not available; return None.
    return None


def run_benchmark(data_dir="data", output_path="reports/tuning_spending_plan_v1.json"):
    ctx = load_context(data_dir)
    budget = 1_000_000

    clean_all = run_clean_benchmark(ctx, budget, domain_filter=None, methods=[
        "most_followed_baseline", "milp_full", "milp_no_cadence", "milp_risk_neutral"
    ])
    clean_gaming = run_clean_benchmark(ctx, budget, domain_filter="gaming_tech", methods=[
        "most_followed_baseline", "milp_full", "milp_no_cadence", "milp_risk_neutral"
    ])
    stress = run_stress_benchmark(ctx, budget=budget)
    dynamic = run_dynamic_budget(ctx, budget=600_000)

    def summarize_clean(result):
        # Add views_per_lakh using per-date total_spend from compact results.
        out = {}
        for method, views in result["per_method_views"].items():
            total_views = int(sum(views))
            # spend not in per_method_views; approximate from per_date compact scores
            total_spend = 0
            for day in result["per_date"]:
                if method in day["results"]:
                    total_spend += int(day["results"][method]["total_spend"])
            vpl = total_views / (total_spend / 100000.0) if total_spend > 0 else 0.0
            base = result["summary"][method]
            base["mean_views"] = int(round(base["mean_views"]))
            base["lift_pct"] = round(float(base["lift_pct"]), 2)
            base["views_per_lakh"] = round(float(vpl), 2)
            out[method] = base
        return out

    clean_all_summary = summarize_clean(clean_all)
    clean_gaming_summary = summarize_clean(clean_gaming)

    report = {
        "benchmark": "tuning_spending_plan_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": {
            "excludes": ["final_test", "unseen_creator_ids"],
            "seen_creators": len(ctx["seen"]),
            "unseen_creators": ctx["unseen_count"],
            "tuning_plan_dates": 5,
        },
        "clean_all": {
            "per_date": clean_all["per_date"],
            "summary": clean_all_summary,
        },
        "clean_gaming": {
            "per_date": clean_gaming["per_date"],
            "summary": clean_gaming_summary,
        },
        "stress": {
            "per_date": stress["per_date"],
            "summary": stress["summary"],
        },
        "dynamic_budget": dynamic,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, separators=(",", ":"), sort_keys=False)
        handle.write("\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tuning-only Agent 4 spending-plan benchmark")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="reports/tuning_spending_plan_v1.json")
    args = parser.parse_args(argv)
    report = run_benchmark(args.data_dir, args.output)
    print(json.dumps({"status": "ok", "output": args.output, "clean_all_methods": list(report["clean_all"]["summary"].keys())}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())