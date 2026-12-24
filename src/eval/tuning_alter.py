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

def make_altered_history(ctx, eligible, d, seed):
    # Returns dict cid -> altered posts for 20% of eligible.
    all_posts = ctx["all_posts"]
    domains = ctx["domains"]
    posts_by_cid = {cid: [p for p in all_posts if p["channel_id"] == cid and p["published_at"] < d] for cid in eligible}
    rng = random.Random(seed)
    n_alt = max(1, int(round(0.2 * len(eligible))))
    altered_ids = sorted(rng.sample(eligible, n_alt))
    # split
    n_spike = n_alt // 3
    n_del = n_alt // 3
    n_swap = n_alt - n_spike - n_del
    spike_ids = altered_ids[:n_spike]
    del_ids = altered_ids[n_spike : n_spike + n_del]
    swap_ids = altered_ids[n_spike + n_del :]

    altered_posts = {cid: copy.deepcopy(posts_by_cid[cid]) for cid in altered_ids}
    # donors
    eligible_donors = [cid for cid in eligible if len(posts_by_cid[cid]) >= 5]
    donors_by_creator = {}
    for cid in eligible:
        donors_by_creator[cid] = sorted(
            other for other in eligible_donors if other != cid and domains.get(other) != domains.get(cid)
        )
    all_posts_map = {cid: posts_by_cid[cid] for cid in eligible}

    for cid in spike_ids:
        _apply_spike(cid, altered_posts[cid], rng)
    for cid in del_ids:
        kept, _ = _apply_deletion(cid, altered_posts[cid], rng)
        altered_posts[cid] = kept
    for cid in swap_ids:
        _apply_topic_swap(cid, altered_posts[cid], domains, donors_by_creator, all_posts_map, rng)

    # Full altered map includes original for non-altered? Return only altered.
    return altered_ids, altered_posts



