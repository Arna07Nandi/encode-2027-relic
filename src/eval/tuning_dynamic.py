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
from src.eval.tuning_inputs import prepare_inputs, _iso
from src.features.influencer_features import extract_features
from src.models.cadence_and_relevance import compute_brief_relevance, estimate_delivery_probs
from src.models.campaign_auditor import CampaignAuditorModel
from src.models.influencer_intel import InfluencerIntelModel
from src.models.spending_plan_milp import solve_spending_plan

def run_dynamic_budget(ctx, budget=600000):
    tuning_start = ctx["tuning_start"]
    all_posts = ctx["all_posts"]
    auditor_p90 = float(getattr(ctx["auditor"], "clean_risk_p90", 0.55))
    per_date = []
    for t in range(5):
        d = tuning_start + timedelta(days=7 * t)
        posts_by_cid = {}
        for p in all_posts:
            if p["published_at"] < d:
                posts_by_cid.setdefault(p["channel_id"], []).append(p)
        inputs = prepare_inputs(ctx, d, posts_by_cid)
        eligible = inputs["eligible"]
        plan = solve_spending_plan(
            eligible,
            inputs["subs"],
            inputs["usual"],
            inputs["y_pred"],
            inputs["y_low"],
            inputs["risk"],
            inputs["delivery"],
            inputs["relevance"],
            budget=budget,
            risk_aversion=0.35,
            auditor_weight=1.0,
            flagged=inputs["flagged"],
            clean_risk_p90=auditor_p90,
        )
        score = evaluate_spending_plan_date(plan["allocations"], inputs["subs"], inputs["future_posts"], budget=budget)
        max_spend = 0
        for cid, alloc in plan["allocations"].items():
            max_spend = max(max_spend, alloc * price_per_post(inputs["subs"][cid]))
        per_date.append(
            {
                "date": _iso(d)[:10],
                "violations": int(len(score["violations"])),
                "mega_creators": int(plan["mega_creators"]),
                "max_creator_spend": int(max_spend),
                "total_spend": int(score["total_spend"]),
                "backed_creators": int(plan["backed_creators"]),
            }
        )
    return {"per_date": per_date}



