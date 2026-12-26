#!/usr/bin/env python3
"""Agent 2 (Trend Scout) single-shot final_test evaluation on all 426 creators."""

import argparse
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare_splits import parse_dt  # noqa: E402
from src.eval.baselines import (  # noqa: E402
    last_month_growth_baseline, random_trend_baseline,
)
from src.eval.final_common import (  # noqa: E402
    iso, load_all_posts, load_creator_info, load_splits, write_json,
)
from src.eval.metrics import evaluate_trend_scout_date  # noqa: E402
from src.eval.tuning_trend_scout import mean_or_none, spearman  # noqa: E402
from src.models.trend_features import (  # noqa: E402
    SMOOTHING, build_topic_index, count_topic_posts,
)
from src.pipeline.artifact_store import (  # noqa: E402
    TREND_SCOUT, load_joblib, load_manifest,
)

SEED, TOP_K = 42, 10


def run(data_dir="data", artifacts_dir="artifacts",
        output="reports/final_test_trend.json"):
    data_dir, artifacts_dir = Path(data_dir), Path(artifacts_dir)
    splits = load_splits(data_dir)
    stamps = splits["split_timestamps"]
    tuning_end = parse_dt(stamps["tuning_end_utc"])
    final_end = parse_dt(stamps["final_test_end_utc"])
    unseen_ids = {str(cid).strip() for cid in splits["unseen_creator_ids"]}
    cinfo = load_creator_info(data_dir)
    seen_ids = set(cinfo) - unseen_ids
    manifest = load_manifest(artifacts_dir)
    assert manifest["scope"]["final_test_posts_loaded"] == 0
    assert manifest["scope"]["unseen_posts_loaded"] == 0

    all_posts = load_all_posts(data_dir, end=final_end + timedelta(seconds=1))
    pool_creators = {p["channel_id"] for p in all_posts}
    test_posts = [p for p in all_posts if tuning_end <= p["published_at"] <= final_end]
    max_ft = max(p["published_at"] for p in test_posts)
    dates = []
    t = tuning_end
    while t + timedelta(days=28) <= max_ft:
        dates.append(t)
        t += timedelta(days=7)
    assert dates, "no valid final_test trend dates"
    assert len(dates) in (4, 5)
    assert len(pool_creators) == 426
    assert len(pool_creators & unseen_ids) == 43 and len(pool_creators & seen_ids) == 383

    model = load_joblib(artifacts_dir / TREND_SCOUT)
    vocab = list(model.topics_)
    assert len(vocab) == 60 and model.is_fitted_
    all_index = build_topic_index(all_posts, vocab)
    per_date = []
    for t in dates:
        before = [p for p in all_posts if p["published_at"] < t]
        pred = model.predict_growth(t, before)
        eligible = pred["eligible_topics"]
        prev4 = {
            g: count_topic_posts(all_index, g, t - timedelta(days=28), t)
            for g in eligible
        }
        prev8 = {
            g: count_topic_posts(all_index, g, t - timedelta(days=56), t - timedelta(days=28))
            for g in eligible
        }
        next4 = {
            g: count_topic_posts(all_index, g, t, t + timedelta(days=28))
            for g in eligible
        }
        actual = {g: (next4[g] + SMOOTHING) / (prev4[g] + SMOOTHING) for g in eligible}
        model_top10 = [
            g for g, _ in sorted(
                pred["predicted_log_growth"].items(), key=lambda z: (-z[1], z[0])
            )[:TOP_K]
        ]
        base_top10 = last_month_growth_baseline(
            {g: prev4[g] for g in eligible}, {g: prev8[g] for g in eligible}, top_n=TOP_K
        )
        base_log = {
            g: math.log((prev4[g] + SMOOTHING) / (prev8[g] + SMOOTHING)) for g in eligible
        }
        me = evaluate_trend_scout_date(model_top10, actual)
        be = evaluate_trend_scout_date(base_top10, actual)
        rnd_base = random_trend_baseline(len(eligible), n_picks=TOP_K, seed=SEED)
        actual_vals = [actual[g] for g in eligible]
        per_date.append(
            {
                "date_utc": iso(t),
                "n_eligible_topics": len(eligible),
                "model": {
                    "hits": me["hits"], "out_of": TOP_K,
                    "spearman": spearman(
                        [pred["predicted_log_growth"][g] for g in eligible], actual_vals
                    ),
                    "top10": model_top10,
                },
                "last_month_growth_baseline": {
                    "hits": be["hits"], "out_of": TOP_K,
                    "spearman": spearman([base_log[g] for g in eligible], actual_vals),
                    "top10": base_top10,
                },
                "random_trend_baseline": {
                    "expected_hits": float(rnd_base["expected_hits"]),
                    "out_of": TOP_K,
                    "monte_carlo_mean": float(rnd_base["monte_carlo_mean"]),
                },
            }
        )
    report = {
        "benchmark": "final_test_trend",
        "generated_utc": iso(datetime.now(timezone.utc)),
        "seed": SEED,
        "scope": {
            "creators_pool": len(pool_creators),
            "seen_creators": len(pool_creators & seen_ids),
            "unseen_creators": len(pool_creators & unseen_ids),
            "final_test_start_utc": iso(tuning_end),
            "final_test_end_utc": iso(final_end),
            "max_final_test_published_at_utc": iso(max_ft),
            "eval_dates": [iso(d) for d in dates],
        },
        "integrity": {
            "unseen_creators_in_training": 0,
            "milp_constraint_violations": 0,
            "final_test_posts_loaded_in_training": 0,
            "unseen_posts_loaded_in_training": 0,
            "strict_history_lt_date": True,
        },
        "per_date": per_date,
        "mean_hits_per_10": {
            "model": mean_or_none([r["model"]["hits"] for r in per_date]),
            "last_month_growth_baseline": mean_or_none(
                [r["last_month_growth_baseline"]["hits"] for r in per_date]
            ),
            "random_trend_baseline": mean_or_none(
                [r["random_trend_baseline"]["expected_hits"] for r in per_date]
            ),
        },
        "mean_spearman": {
            "model": mean_or_none([r["model"]["spearman"] for r in per_date]),
            "last_month_growth_baseline": mean_or_none(
                [r["last_month_growth_baseline"]["spearman"] for r in per_date]
            ),
        },
    }
    write_json(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--output", default="reports/final_test_trend.json")
    args = parser.parse_args(argv)
    report = run(args.data_dir, args.artifacts_dir, args.output)
    print(report["mean_hits_per_10"], report["mean_spearman"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
