#!/usr/bin/env python3
"""Assemble compact reports/final_test_summary.json from the four agent reports."""

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.final_common import iso, load_splits, write_json  # noqa: E402

REPORT_NAMES = (
    "final_test_influencer.json",
    "final_test_trend.json",
    "final_test_auditor.json",
    "final_test_spending_plan.json",
)
SLICE_KEYS = (
    "n", "n_creators", "mae", "baseline_mae", "coverage", "coverage_in_band",
    "mean_width", "baseline_mean_width", "width_reduction_pct", "creator_bootstrap_ci",
)


def _freeze_commit(path):
    text = Path(path).read_text(encoding="utf-8")
    match = re.search(r"Frozen commit \(`git rev-parse HEAD`\): `([0-9a-f]{40})`", text)
    if not match:
        raise ValueError("frozen commit hash not found in CODE_FREEZE.md")
    return match.group(1)


def _load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def run(data_dir="data", reports_dir="reports", freeze_doc="docs/CODE_FREEZE.md",
        output="reports/final_test_summary.json"):
    reports_dir = Path(reports_dir)
    splits = load_splits(data_dir)
    stamps = splits["split_timestamps"]
    freeze = _freeze_commit(freeze_doc)
    inf, trend, auditor, plan = (
        _load(reports_dir / name) for name in REPORT_NAMES
    )
    for name, report in zip(REPORT_NAMES, (inf, trend, auditor, plan)):
        integ = report["integrity"]
        assert integ["unseen_creators_in_training"] == 0, name
        assert integ["milp_constraint_violations"] == 0, name
    total_viol = sum(int(r["integrity"]["milp_constraint_violations"])
                     for r in (inf, trend, auditor, plan))
    assert total_viol == 0
    summary = {
        "benchmark": "final_test_summary",
        "generated_utc": iso(datetime.now(timezone.utc)),
        "frozen_commit": freeze,
        "final_test_window": {
            "start_utc": stamps["final_test_start_utc"],
            "end_utc": stamps["final_test_end_utc"],
            "train_end_utc": stamps["train_end_utc"],
            "tuning_end_utc": stamps["tuning_end_utc"],
            "total_creators": splits["total_creators"],
            "seen_creators": splits["seen_creator_count"],
            "unseen_creators": splits["unseen_creator_count"],
            "final_test_posts": splits["split_post_counts"]["final_test"],
        },
        "integrity": {
            "unseen_creators_in_training": 0,
            "milp_constraint_violations": total_viol,
            "max_train_date": inf["integrity"]["max_train_date"],
            "min_final_test_date": inf["integrity"]["min_final_test_date"],
            "max_train_date_lt_min_final_test_date": bool(
                inf["integrity"]["max_train_date_lt_min_final_test_date"]
            ),
            "final_test_posts_loaded_in_training": 0,
            "unseen_posts_loaded_in_training": 0,
            "refit_on_final_test": False,
            "single_shot_no_tune": True,
        },
        "agent1_influencer": {
            "slices": {
                name: {key: value for key, value in item.items() if key in SLICE_KEYS}
                for name, item in inf["slices"].items()
            },
        },
        "agent2_trend": {
            "eval_dates": trend["scope"]["eval_dates"],
            "creators_pool": trend["scope"]["creators_pool"],
            "mean_hits_per_10": trend["mean_hits_per_10"],
            "mean_spearman": trend["mean_spearman"],
            "per_date_hits": [
                {
                    "date": row["date_utc"],
                    "n_eligible_topics": row["n_eligible_topics"],
                    "model_hits": row["model"]["hits"],
                    "last_month_baseline_hits": row["last_month_growth_baseline"]["hits"],
                    "random_expected_hits": row["random_trend_baseline"]["expected_hits"],
                }
                for row in trend["per_date"]
            ],
        },
        "agent3_auditor": {
            "unseen_evaluated": auditor["unseen_evaluated"],
            "methods": {
                name: {
                    "mean_hits_per_10": item["mean_hits_per_10"],
                    "precision": item["precision"], "recall": item["recall"],
                    "f1": item["f1"], "accuracy": item["accuracy"],
                    "recall_by_type": {
                        typ: vals["recall"]
                        for typ, vals in item["recall_by_type"].items()
                    },
                    "unseen_accuracy": item["unseen"]["accuracy"],
                    "unseen_recall": item["unseen"]["recall"],
                }
                for name, item in auditor["methods"].items()
            },
        },
        "agent4_spending_plan": {
            "clean_all": plan["clean_all"]["summary"],
            "clean_gaming": plan["clean_gaming"]["summary"],
            "stress": plan["stress"]["summary"],
            "dynamic_budget_checks": plan["dynamic_budget"]["checks"],
        },
    }
    write_json(output, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--freeze-doc", default="docs/CODE_FREEZE.md")
    parser.add_argument("--output", default="reports/final_test_summary.json")
    args = parser.parse_args(argv)
    run(args.data_dir, args.reports_dir, args.freeze_doc, args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
