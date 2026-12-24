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


