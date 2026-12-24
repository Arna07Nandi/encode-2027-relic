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

# Re-export all tuning modules' public functions.
from src.eval.tuning_context import load_context, _group_posts
from src.eval.tuning_inputs import (
    eligible_ids,
    prepare_inputs,
    _filter_inputs,
    _compact_score,
    _iso,
    _median_or_zero,
)
from src.eval.tuning_alter import make_altered_history
from src.eval.tuning_clean import run_clean_benchmark
from src.eval.tuning_stress import run_stress_benchmark
from src.eval.tuning_dynamic import run_dynamic_budget