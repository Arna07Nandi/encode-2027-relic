"""Tuning-only helpers for Agent 4 spending-plan benchmark."""

import copy
import json
import math
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.constants import price_per_post
from src.data.prepare_splits import parse_dt
from src.eval.baselines import (
    _apply_deletion,
    _apply_spike,
    _apply_topic_swap,
    generate_auditor_draws,
    most_followed_baseline,
)
from src.eval.metrics import evaluate_spending_plan_date
from src.eval.tuning_scope import load_seen_posts_before
from src.features.influencer_features import extract_features
from src.models.cadence_and_relevance import compute_brief_relevance, estimate_delivery_probs
from src.models.campaign_auditor import CampaignAuditorModel
from src.models.influencer_intel import InfluencerIntelModel
from src.models.spending_plan_milp import solve_spending_plan

def load_context(data_dir):
    data_dir = Path(data_dir)
    with open(data_dir / "splits.json", "r", encoding="utf-8") as handle:
        splits = json.load(handle)
    train_end = parse_dt(splits["split_timestamps"]["train_end_utc"])
    tuning_start = parse_dt(splits["split_timestamps"]["tuning_start_utc"])
    tuning_end = parse_dt(splits["split_timestamps"]["tuning_end_utc"])

    all_posts, seen, domains, unseen_count = load_seen_posts_before(data_dir, tuning_end)
    train_posts = [p for p in all_posts if p["published_at"] < train_end]

    # Fit train / cqr cal split.
    calib_start = train_end - timedelta(days=56)
    fit_train = [p for p in train_posts if p["published_at"] < calib_start]
    calib = [p for p in train_posts if p["published_at"] >= calib_start]

    creator_rows = {}
    import csv

    with open(data_dir / "creators.csv", "r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cid = str(row["channel_id"]).strip()
            if cid in seen:
                creator_rows[cid] = int(row["subscriber_count"])

    # Train plan model.
    from src.features.influencer_features import build_history_index

    history_index = build_history_index(history_by_creator=_group_posts(train_posts))
    fit_base = extract_features(fit_train, history_by_creator=None, mode="plan", history_index=history_index)
    cal_base = extract_features(calib, history_by_creator=None, mode="plan", history_index=history_index)

    def _keep(bundle):
        meta = bundle["meta"]
        keep = np.array([m["target"] is not None for m in meta], dtype=bool)
        X = np.asarray(bundle["X"], dtype=float)[keep]
        y = np.asarray([m["target"] for m in meta if m["target"] is not None], dtype=float)
        n_allowed = np.asarray([m["n_allowed"] for m in meta if m["target"] is not None], dtype=float)
        vol = np.asarray([m["volatility_ratio"] for m in meta if m["target"] is not None], dtype=float)
        return X, y, n_allowed, vol

    X_fit, y_fit, n_fit, v_fit = _keep(fit_base)
    X_cal, y_cal, n_cal, v_cal = _keep(cal_base)
    model = InfluencerIntelModel(mode="plan", seed=42, n_jobs=1)
    model.fit(X_fit, y_fit, X_cal, y_cal, n_allowed=n_cal, volatility_ratio=v_cal)

    # Auditor model.
    train_by_cid = _group_posts(train_posts)
    train_draws = generate_auditor_draws(train_by_cid, domains, n_draws=15, sample_size=50, seed=2025)
    auditor = CampaignAuditorModel(views_only=False).fit(train_draws)

    return {
        "data_dir": data_dir,
        "splits": splits,
        "train_end": train_end,
        "tuning_start": tuning_start,
        "tuning_end": tuning_end,
        "all_posts": all_posts,
        "seen": seen,
        "domains": domains,
        "unseen_count": unseen_count,
        "creator_subs": creator_rows,
        "model": model,
        "auditor": auditor,
        "_inputs_cache": {},
    }




def _group_posts(posts):
    grouped = {}
    for post in posts:
        grouped.setdefault(post["channel_id"], []).append(post)
    return grouped



