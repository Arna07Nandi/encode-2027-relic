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


def spearman(xs, ys):
    if len(xs) < 3 or np.std(xs) <= 0.0 or np.std(ys) <= 0.0:
        return None
    rho = float(spearmanr(xs, ys).statistic)
    return None if not math.isfinite(rho) else rho


def mean_or_none(values):
    clean = [float(v) for v in values if v is not None]
    return float(sum(clean) / len(clean)) if clean else None


def run_trend_scout(train_posts, all_posts, train_end, tuning_start, tuning_end):
    vocab = build_topic_vocab(train_posts, TOP_K, MIN_CREATORS)
    model = TrendScoutModel(top_k=TOP_K, min_creators=MIN_CREATORS).fit(train_posts, train_end)
    print(f"[trend] vocab={len(vocab)} snapshots={len(model.snapshot_dates_)}", flush=True)
    all_index = build_topic_index(all_posts, vocab)
    per_date = []
    for i in range(N_TUNING_DATES):
        t = tuning_start + timedelta(days=7 * i)
        if t + timedelta(days=28) > tuning_end:
            raise ValueError(f"Tuning date {iso(t)} leaves the tuning window")
        before = [p for p in all_posts if p["published_at"] < t]
        pred = model.predict_growth(t, before)
        eligible = pred["eligible_topics"]
        prev4 = {g: count_topic_posts(all_index, g, t - timedelta(days=28), t) for g in eligible}
        prev8 = {g: count_topic_posts(all_index, g, t - timedelta(days=56), t - timedelta(days=28)) for g in eligible}
        next4 = {g: count_topic_posts(all_index, g, t, t + timedelta(days=28)) for g in eligible}
        actual = {g: (next4[g] + SMOOTHING) / (prev4[g] + SMOOTHING) for g in eligible}
        model_top10 = [g for g, _ in sorted(pred["predicted_log_growth"].items(), key=lambda z: (-z[1], z[0]))[:10]]
        base_top10 = last_month_growth_baseline(
            {g: prev4[g] for g in eligible}, {g: prev8[g] for g in eligible}, top_n=10
        )
        base_log = {g: math.log((prev4[g] + SMOOTHING) / (prev8[g] + SMOOTHING)) for g in eligible}
        me, be = evaluate_trend_scout_date(model_top10, actual), evaluate_trend_scout_date(base_top10, actual)
        rnd = random_trend_baseline(len(eligible), n_picks=10, seed=42)
        actual_vals = [actual[g] for g in eligible]
        per_date.append({
            "date_utc": iso(t), "n_eligible_topics": len(eligible), "top_k_fastest": me["top_k"],
            "model": {"hits": me["hits"], "out_of": 10,
                      "spearman": spearman([pred["predicted_log_growth"][g] for g in eligible], actual_vals),
                      "top10": model_top10},
            "last_month_growth_baseline": {"hits": be["hits"], "out_of": 10,
                                           "spearman": spearman([base_log[g] for g in eligible], actual_vals),
                                           "top10": base_top10},
            "random_trend_baseline": {"expected_hits": float(rnd["expected_hits"]), "out_of": 10,
                                      "monte_carlo_mean": float(rnd["monte_carlo_mean"])},
        })
        print(f"[trend] {iso(t)} eligible={len(eligible)} model_hits={me['hits']}/10 baseline_hits={be['hits']}/10", flush=True)
    return {
        "vocab": {"top_k": TOP_K, "min_creators": MIN_CREATORS, "n_topics": len(vocab), "topics": vocab},
        "train_snapshots": len(model.snapshot_dates_),
        "per_date": per_date,
        "mean_hits_per_10": {
            "model": mean_or_none([r["model"]["hits"] for r in per_date]),
            "last_month_growth_baseline": mean_or_none([r["last_month_growth_baseline"]["hits"] for r in per_date]),
            "random_trend_baseline": mean_or_none([r["random_trend_baseline"]["expected_hits"] for r in per_date]),
        },
        "mean_spearman": {
            "model": mean_or_none([r["model"]["spearman"] for r in per_date]),
            "last_month_growth_baseline": mean_or_none([r["last_month_growth_baseline"]["spearman"] for r in per_date]),
        },
    }


def run_campaign_auditor(all_posts, domains, train_end):
    train_by, tuning_by = {}, {cid: [] for cid in sorted(domains)}
    for post in all_posts:
        tuning_by.setdefault(post["channel_id"], []).append(post)
        if post["published_at"] < train_end:
            train_by.setdefault(post["channel_id"], []).append(post)
    train_draws = generate_auditor_draws(train_by, domains, N_TRAIN_DRAWS, SAMPLE_SIZE, TRAIN_SEED)
    tuning_draws = generate_auditor_draws(tuning_by, domains, N_TUNING_DRAWS, SAMPLE_SIZE, TUNING_SEED)
    models = {"full": CampaignAuditorModel().fit(train_draws),
              "views_only": CampaignAuditorModel(views_only=True).fit(train_draws)}
    print(f"[auditor] train_draws={len(train_draws)} tuning_draws={len(tuning_draws)}", flush=True)
    names = ("model_full", "model_views_only", "auditor_jump_baseline")
    totals = {name: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "hits_per_draw": [],
                     "type_hits": {"spike": 0, "deletion": 0, "topic_swap": 0},
                     "type_total": {"spike": 0, "deletion": 0, "topic_swap": 0}}
              for name in names}
    for draw in tuning_draws:
        posts_by_creator = draw["posts_by_creator"]
        altered = set(draw["altered_creator_ids"])
        types = {cid: d["type"] for cid, d in draw["alterations"].items()}
        creators = set(posts_by_creator)
        scored_full = models["full"].score_draw(posts_by_creator)
        scored_views = models["views_only"].score_draw(posts_by_creator)
        flags = {
            "model_full": {cid for cid, item in scored_full.items() if item["flagged"]},
            "model_views_only": {cid for cid, item in scored_views.items() if item["flagged"]},
            "auditor_jump_baseline": set(auditor_jump_baseline(posts_by_creator)["flagged_creator_ids"]),
        }
        for name, flagged in flags.items():
            acc = totals[name]
            tp = len(flagged & altered)
            acc["tp"] += tp
            acc["fp"] += len(flagged - altered)
            acc["fn"] += len(altered - flagged)
            acc["tn"] += len(creators - flagged - altered)
            acc["hits_per_draw"].append(tp)
            for typ in ("spike", "deletion", "topic_swap"):
                ids = {cid for cid in altered if types.get(cid) == typ}
                acc["type_total"][typ] += len(ids)
                acc["type_hits"][typ] += len(flagged & ids)
        print(f"[auditor] draw {draw['draw_index']:02d} hits full={len(flags['model_full'] & altered)}/10 "
              f"views_only={len(flags['model_views_only'] & altered)}/10 baseline={len(flags['auditor_jump_baseline'] & altered)}/10", flush=True)
    methods, n_instances = {}, N_TUNING_DRAWS * SAMPLE_SIZE
    for name in names:
        acc = totals[name]
        tp, fp, fn, tn = acc["tp"], acc["fp"], acc["fn"], acc["tn"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        by_type = {}
        for typ, out_of in (("spike", 3), ("deletion", 3), ("topic_swap", 4)):
            hits, total = acc["type_hits"][typ], acc["type_total"][typ]
            by_type[typ] = {"hits_total": hits, "total": total,
                            "mean_hits_per_draw": hits / N_TUNING_DRAWS, "out_of": out_of,
                            "recall": hits / total if total else 0.0}
        methods[name] = {
            "mean_hits_per_draw_out_of_10": sum(acc["hits_per_draw"]) / N_TUNING_DRAWS,
            "precision_at_10": sum(acc["hits_per_draw"]) / (N_TUNING_DRAWS * 10),
            "recall_at_10": sum(acc["hits_per_draw"]) / (N_TUNING_DRAWS * 10),
            "accuracy": (tp + tn) / n_instances if n_instances else 0.0,
            "precision": precision, "recall": recall, "f1": f1,
            "per_draw_hits_out_of_10": acc["hits_per_draw"], "recall_by_type": by_type,
        }
    return {"tuning_draws": N_TUNING_DRAWS, "sample_size": SAMPLE_SIZE, "tuning_draw_seed": TUNING_SEED,
            "train_draws": N_TRAIN_DRAWS, "train_draw_seed": TRAIN_SEED, "methods": methods}


def run_benchmark(data_dir="data", report_path="reports/tuning_scout_auditor_v2.json"):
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
        "benchmark": "tuning_scout_auditor_v2",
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
        json.dump(report, handle, indent=2, sort_keys=False)
        handle.write("\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tuning-only Trend Scout + Campaign Auditor benchmark v2")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--report", "--output", dest="report", default="reports/tuning_scout_auditor_v2.json")
    args = parser.parse_args(argv)
    print(json.dumps(run_benchmark(args.data_dir, args.report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
