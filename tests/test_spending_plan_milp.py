import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.constants import validate_spending_plan, creator_spend_cap
from src.models.cadence_and_relevance import estimate_delivery_probs
from src.models.spending_plan_milp import solve_spending_plan


def _toy():
    # 4 cheap creators + 1 expensive; budget 100000.
    creators = ["a", "b", "c", "d", "e"]
    subs = {"a": 5000, "b": 5000, "c": 5000, "d": 5000, "e": 1000000}
    usual = {c: 100.0 for c in creators}
    y_pred = {c: 0.5 for c in creators}
    y_low = {c: 0.1 for c in creators}
    risk = {"a": 0.1, "b": 0.1, "c": 0.1, "d": 0.1, "e": 0.9}
    probs = {c: (0.9, 0.7, 0.5) for c in creators}
    relevance = {c: 1.0 for c in creators}
    return creators, subs, usual, y_pred, y_low, risk, probs, relevance


def test_exact_optimality_toy():
    creators, subs, usual, y_pred, y_low, risk, probs, relevance = _toy()
    plan = solve_spending_plan(
        creators, subs, usual, y_pred, y_low, risk, probs, relevance, budget=100000
    )
    assert plan["solver_status"] == 0
    assert validate_spending_plan(plan["allocations"], subs, budget=100000) == []
    # e is high risk and should be avoided if enough lower-risk creators.
    assert "e" not in plan["allocations"] or plan["allocations"].get("e", 0) == 0
    assert plan["backed_creators"] >= 4


def test_dynamic_budgets():
    creators, subs, usual, y_pred, y_low, risk, probs, relevance = _toy()
    for budget in (1_000_000, 600_000, 250_000):
        plan = solve_spending_plan(
            creators, subs, usual, y_pred, y_low, risk, probs, relevance, budget=budget
        )
        assert validate_spending_plan(plan["allocations"], subs, budget=budget) == []
        if budget == 600_000:
            assert plan["mega_creators"] == 0
            for cid, posts in plan["allocations"].items():
                assert posts * 300000 <= 210000 or subs[cid] < 1000000


def test_monotonicity_z():
    creators, subs, usual, y_pred, y_low, risk, probs, relevance = _toy()
    plan = solve_spending_plan(
        creators, subs, usual, y_pred, y_low, risk, probs, relevance, budget=100000
    )
    for row in plan["breakdown"]:
        z = row["z"]
        assert z[1] <= z[0]
        assert z[2] <= z[1]
        assert row["posts"] == sum(z)


def test_poisson_delivery_monotonicity():
    dates = [datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=i * 3) for i in range(5)]
    plan_date = datetime(2026, 2, 1, tzinfo=timezone.utc)
    p1, p2, p3 = estimate_delivery_probs(dates, plan_date)
    assert p1 >= p2 >= p3 >= 0.0
    assert p1 <= 1.0


def test_high_risk_avoidance():
    creators = ["low1", "low2", "low3", "low4", "high"]
    subs = {c: 5000 for c in creators}
    usual = {c: 50.0 for c in creators}
    y_pred = {c: 1.0 for c in creators}
    y_low = {c: 0.5 for c in creators}
    risk = {"low1": 0.1, "low2": 0.1, "low3": 0.1, "low4": 0.1, "high": 0.9}
    probs = {c: (0.8, 0.6, 0.4) for c in creators}
    relevance = {c: 1.0 for c in creators}
    plan = solve_spending_plan(
        creators, subs, usual, y_pred, y_low, risk, probs, relevance, budget=100000
    )
    assert plan["allocations"].get("high", 0) == 0


def test_zero_leakage_posts_on_or_after_plan_ignored():
    # Posts on/after plan date must not affect delivery probs.
    plan_date = datetime(2026, 3, 1, tzinfo=timezone.utc)
    before = [plan_date - timedelta(days=5), plan_date - timedelta(days=10)]
    p_before = estimate_delivery_probs(before, plan_date)
    with_future = before + [plan_date, plan_date + timedelta(days=2)]
    p_future = estimate_delivery_probs(with_future, plan_date)
    assert p_before == p_future

    # Also cadence counts only strict before.
    before2 = [plan_date - timedelta(days=1)]
    p2 = estimate_delivery_probs(before2, plan_date)
    assert p2[0] > 0.0
