import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.cadence_and_relevance import estimate_delivery_probs
from src.models.spending_plan_milp import solve_spending_plan


def _simple_fixture(creators, risk):
    subs = {c: 5000 for c in creators}
    usual = {c: 100.0 for c in creators}
    y_pred = {c: 0.5 for c in creators}
    y_low = {c: 0.1 for c in creators}
    probs = {c: (0.9, 0.7, 0.5) for c in creators}
    relevance = {c: 1.0 for c in creators}
    return subs, usual, y_pred, y_low, risk, probs, relevance


def test_clean_creators_have_zero_risk_penalty():
    creators = ["a", "b", "c", "d"]
    risk = {c: 0.35 for c in creators}
    subs, usual, y_pred, y_low, risk, probs, relevance = _simple_fixture(creators, risk)
    plan = solve_spending_plan(
        creators, subs, usual, y_pred, y_low, risk, probs, relevance,
        budget=100000, clean_risk_p90=0.55,
    )
    assert all(row["w_audit"] == 1.0 for row in plan["breakdown"])
    assert all(not row["excluded"] for row in plan["breakdown"])


def test_high_risk_and_flagged_are_avoided_or_taxed():
    # Enough clean creators: flagged and very high risk are hard-excluded.
    creators = ["a", "b", "c", "d", "f"]
    risk = {"a": 0.2, "b": 0.2, "c": 0.2, "d": 0.2, "f": 0.35}
    subs, usual, y_pred, y_low, risk, probs, relevance = _simple_fixture(creators, risk)
    plan = solve_spending_plan(
        creators, subs, usual, y_pred, y_low, risk, probs, relevance,
        budget=100000, flagged={"f": True},
    )
    row_f = next(r for r in plan["breakdown"] if r["creator_id"] == "f")
    assert row_f["excluded"] is True
    assert row_f["w_audit"] == 0.0
    assert plan["allocations"].get("f", 0) == 0

    # Fewer than 4 safe creators: keep high risk but apply a steep tax.
    creators2 = ["a", "b", "c", "h"]
    risk2 = {"a": 0.2, "b": 0.2, "c": 0.2, "h": 0.9}
    subs, usual, y_pred, y_low, risk2, probs, relevance = _simple_fixture(
        creators2, risk2
    )
    plan2 = solve_spending_plan(
        creators2, subs, usual, y_pred, y_low, risk2, probs, relevance,
        budget=100000, clean_risk_p90=0.55,
    )
    row_h = next(r for r in plan2["breakdown"] if r["creator_id"] == "h")
    assert row_h["w_audit"] < 0.20
    assert "h" in plan2["allocations"]


def test_cadence_toggle_changes_allocations():
    plan_date = datetime(2026, 3, 1, tzinfo=timezone.utc)
    low_dates = [plan_date - timedelta(days=x) for x in (2, 10)]
    steady_dates = [plan_date - timedelta(days=x) for x in range(1, 10)]
    p_low = estimate_delivery_probs(low_dates, plan_date)
    p_steady = estimate_delivery_probs(steady_dates, plan_date)
    assert p_low[2] < 0.5
    assert p_steady[2] > 0.9
    creators = ["a", "b", "c", "d", "e"]
    subs = {c: 5000 for c in creators}
    usual = {"a": 1000.0, "b": 1000.0, "c": 1000.0, "d": 1000.0, "e": 1500.0}
    y_pred = {c: 0.0 for c in creators}
    y_low = {c: 0.0 for c in creators}
    risk = {c: 0.35 for c in creators}
    delivery = {c: p_steady for c in creators}
    delivery["e"] = p_low
    relevance = {c: 1.0 for c in creators}
    full = solve_spending_plan(
        creators, subs, usual, y_pred, y_low, risk, delivery, relevance, budget=50000
    )
    no_cadence = solve_spending_plan(
        creators, subs, usual, y_pred, y_low, risk,
        {c: (1.0, 1.0, 1.0) for c in creators}, relevance, budget=50000,
    )
    assert full["allocations"] != no_cadence["allocations"]
    assert no_cadence["allocations"].get("e", 0) > full["allocations"].get("e", 0)
