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


