#!/usr/bin/env python3
"""Tuning-only Trend Scout + Campaign Auditor benchmark. final_test and
unseen creators are never loaded; Trend Scout trains on train snapshots
(t + 28d <= train_end) and scores tuning_start + 7*i (i=0..4); Campaign
Auditor fits on train-only draws (seed=2025), scores 20 tuning draws (seed=1001).
"""

import argparse
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare_splits import parse_dt  # noqa: E402
from src.eval.tuning_scope import iso, load_seen_posts_before  # noqa: E402
from src.eval.baselines import (  # noqa: E402
    auditor_jump_baseline, generate_auditor_draws,
    last_month_growth_baseline, random_trend_baseline,
)
from src.eval.metrics import evaluate_trend_scout_date  # noqa: E402
from src.models.campaign_auditor import CampaignAuditorModel  # noqa: E402
from src.models.trend_scout import (  # noqa: E402
    SMOOTHING, TrendScoutModel, build_topic_index, build_topic_vocab,
    count_topic_posts,
)

TOP_K, MIN_CREATORS = 60, 5
N_TUNING_DATES, N_TUNING_DRAWS, SAMPLE_SIZE = 5, 20, 50
TUNING_SEED, TRAIN_SEED, N_TRAIN_DRAWS = 1001, 2025, 15


from src.eval.tuning_trend_scout import run_trend_scout, mean_or_none  # noqa: E402
from src.eval.tuning_campaign_auditor import run_campaign_auditor  # noqa: E402


def run_benchmark(data_dir="data", report_path="reports/tuning_scout_auditor_v3.json"):
    with open(Path(data_dir) / "splits.json", "r", encoding="utf-8") as handle:
        stamps = json.load(handle)["split_timestamps"]
    train_end = parse_dt(stamps["train_end_utc"])
    tuning_start = parse_dt(stamps["tuning_start_utc"])
    tuning_end = parse_dt(stamps["tuning_end_utc"])
    all_posts, seen, domains, unseen_count = load_seen_posts_before(data_dir, tuning_end)
    train_posts = [p for p in all_posts if p["published_at"] < train_end]
    tuning_posts = [p for p in all_posts if train_end <= p["published_at"] < tuning_end]
    max_used = max(p["published_at"] for p in all_posts)
    if max_used >= tuning_end:
        raise RuntimeError("Final test window leaked into tuning loader")
    print(f"[scope] seen_creators={len(seen)} unseen_excluded={unseen_count} train_posts={len(train_posts)} "
          f"tuning_posts={len(tuning_posts)} max_post={iso(max_used)} tuning_end={iso(tuning_end)}", flush=True)
    report = {
        "benchmark": "tuning_scout_auditor_v3",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": {"excludes": ["final_test", "unseen_creator_ids"], "seen_creators": len(seen),
                  "unseen_creators": unseen_count, "train_posts": len(train_posts),
                  "tuning_posts": len(tuning_posts), "max_post_published_at_utc": iso(max_used),
                  "tuning_end_utc": iso(tuning_end), "final_test_posts_loaded": 0, "unseen_posts_loaded": 0},
        "seed": 42,
        "trend_scout": run_trend_scout(train_posts, all_posts, train_end, tuning_start, tuning_end),
        "campaign_auditor": run_campaign_auditor(all_posts, domains, train_end),
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, separators=(",", ":"), sort_keys=False)
        handle.write("\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tuning-only Trend Scout + Campaign Auditor benchmark v3")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--report", "--output", dest="report", default="reports/tuning_scout_auditor_v3.json")
    args = parser.parse_args(argv)
    print(json.dumps(run_benchmark(args.data_dir, args.report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
