"""Input normalization helpers for the MILP spending plan."""

import math
from fractions import Fraction

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from src.core.constants import (
    DEFAULT_BUDGET,
    MEGA_SUBSCRIBER_THRESHOLD,
    creator_spend_cap,
    price_per_post,
    validate_spending_plan,
)
from src.models.cadence_and_relevance import estimate_delivery_probs


def _as_mapping(value, default=None):
    if value is None:
        return {} if default is None else default
    if isinstance(value, dict):
        return value
    return {}


def _clip(value, low, high):
    return max(low, min(high, float(value)))


def _normalize_creator_payloads(*args, **kwargs):
    # Accept a list of dicts.
    if args and isinstance(args[0], list) and args[0] and isinstance(args[0][0], dict):
        rows = args[0]
        out = []
        for row in rows:
            out.append(dict(row))
        return out, kwargs

    # Accept mapping creator_id -> dict.
    if args and isinstance(args[0], dict) and args[0] and not isinstance(list(args[0].values())[0], (int, float, str, tuple, list)):
        rows = []
        for cid, payload in args[0].items():
            item = dict(payload or {})
            item.setdefault("id", cid)
            item.setdefault("creator_id", cid)
            rows.append(item)
        return rows, kwargs

    # Positional compact form.
    eligible = kwargs.pop("eligible_creators", kwargs.pop("eligible", kwargs.pop("creators", None)))
    if eligible is None and args:
        eligible = args[0]
        args = args[1:]
    subs = kwargs.pop("creator_subs", kwargs.pop("subs", kwargs.pop("subscribers", None)))
    if subs is None and args:
        subs = args[0]
        args = args[1:]
    usual = kwargs.pop("usual_results", kwargs.pop("usual", kwargs.pop("usual_result", None)))
    if usual is None and args:
        usual = args[0]
        args = args[1:]
    y_pred = kwargs.pop("y_pred", kwargs.pop("y_predictions", None))
    if y_pred is None and args:
        y_pred = args[0]
        args = args[1:]
    y_low = kwargs.pop("y_low", kwargs.pop("y_lows", None))
    if y_low is None and args:
        y_low = args[0]
        args = args[1:]
    risk = kwargs.pop("risk_scores", kwargs.pop("risk", None))
    if risk is None and args:
        risk = args[0]
        args = args[1:]
    delivery = kwargs.pop("delivery_probs", kwargs.pop("delivery_probabilities", kwargs.pop("p", None)))
    if delivery is None and args:
        delivery = args[0]
        args = args[1:]
    relevance = kwargs.pop("relevance", kwargs.pop("relevance_scores", None))
    if relevance is None and args:
        relevance = args[0]
        args = args[1:]

    eligible = list(eligible) if eligible is not None else []
    subs = _as_mapping(subs)
    usual = _as_mapping(usual)
    y_pred = _as_mapping(y_pred)
    y_low = _as_mapping(y_low)
    risk = _as_mapping(risk)
    delivery = _as_mapping(delivery)
    relevance = _as_mapping(relevance)

    rows = []
    for raw_cid in eligible:
        cid = str(raw_cid)
        rows.append(
            {
                "id": cid,
                "creator_id": cid,
                "subscribers": subs.get(cid, subs.get(raw_cid, 0)),
                "usual": usual.get(cid, usual.get(raw_cid, 0.0)),
                "y_pred": y_pred.get(cid, y_pred.get(raw_cid, 0.0)),
                "y_low": y_low.get(cid, y_low.get(raw_cid, -1.39)),
                "risk_score": risk.get(cid, risk.get(raw_cid, 0.0)),
                "delivery_probs": delivery.get(cid, delivery.get(raw_cid, (1.0, 1.0, 1.0))),
                "relevance": relevance.get(cid, relevance.get(raw_cid, 1.0)),
            }
        )
    return rows, kwargs


def _prepare_rows(*args, **kwargs):
    rows, kwargs = _normalize_creator_payloads(*args, **kwargs)
    budget = kwargs.pop("budget", DEFAULT_BUDGET)
    risk_aversion = float(kwargs.pop("risk_aversion", 0.35))
    auditor_weight = float(kwargs.pop("auditor_weight", 1.0))
    auditor_threshold = float(kwargs.pop("auditor_threshold", 0.70))
    min_lower = int(kwargs.pop("min_lower_risk_creators", 4))

    normalized = []
    for row in rows:
        cid = str(row.get("id", row.get("creator_id", row.get("cid"))))
        subs = int(row.get("subscribers", row.get("subscriber_count", 0)))
        price = int(row.get("price", row.get("price_per_post", price_per_post(subs))))
        usual = float(row.get("usual", row.get("usual_result", 0.0)))
        yp = float(row.get("y_pred", row.get("prediction", 0.0)))
        yl = float(row.get("y_low", row.get("downside", -1.39)))
        risk_score = float(row.get("risk_score", row.get("risk", 0.0)))
        probs = row.get("delivery_probs", row.get("delivery", row.get("p", (1.0, 1.0, 1.0))))
        if isinstance(probs, (list, tuple)):
            p1, p2, p3 = (float(x) for x in probs)
        else:
            p1 = p2 = p3 = float(probs)
        relevance = float(row.get("relevance", row.get("relevance_score", 1.0)))
        normalized.append(
            {
                "id": cid,
                "subscribers": subs,
                "price": price,
                "usual": usual,
                "y_pred": yp,
                "y_low": yl,
                "risk_score": risk_score,
                "p": (p1, p2, p3),
                "relevance": relevance,
            }
        )

    # Hard-exclude high-risk creators if enough lower-risk creators are feasible.
    cap = creator_spend_cap(budget)
    feasible_lower = [
        r for r in normalized if r["risk_score"] < auditor_threshold and Fraction(r["price"], 1) <= cap
    ]
    lower_prices = sorted(r["price"] for r in feasible_lower)
    exclude_high = (
        len(feasible_lower) >= min_lower
        and len(lower_prices) >= min_lower
        and sum(lower_prices[:min_lower]) <= budget
    )

    for row in normalized:
        if exclude_high and row["risk_score"] >= auditor_threshold:
            row["excluded"] = True
        else:
            row["excluded"] = False
        row["w_audit"] = 0.0 if row["excluded"] else max(1.0 - auditor_weight * row["risk_score"], 0.0)

    return normalized, float(budget), risk_aversion, auditor_weight


def _value_for(row, k, risk_aversion):
    if row["w_audit"] <= 0.0:
        return 0.0
    usual = row["usual"]
    yp = _clip(row["y_pred"], -3.0, 3.0)
    yl = _clip(row["y_low"], -4.0, 3.0)
    v_med = max((usual + 1.0) * math.exp(yp) - 1.0, 0.0)
    v_low = max((usual + 1.0) * math.exp(yl) - 1.0, 0.0)
    v_risk = (1.0 - risk_aversion) * v_med + risk_aversion * v_low
    p_k = row["p"][k - 1]
    return float(v_risk * p_k * row["w_audit"] * row["relevance"])


