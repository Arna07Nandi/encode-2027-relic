"""Hinged auditor risk weighting for the MILP spending plan."""

from fractions import Fraction

import numpy as np

from src.core.constants import creator_spend_cap


def _clamp(value, low, high):
    return max(low, min(high, float(value)))


def apply_risk_weights(rows, budget, auditor_weight, clean_risk_p90=0.55, min_lower=4):
    """Set excluded and w_audit on each row with a leak-free hinged tax."""
    clean_p90 = _clamp(clean_risk_p90, 0.40, 0.70)
    risks = [row["risk_score"] for row in rows]
    draw_p75 = float(np.percentile(risks, 75)) if risks else 0.0
    tau = min(max(clean_p90, draw_p75), 0.999999)
    hard = max(0.75, tau + 0.15)
    cap = creator_spend_cap(budget)
    exclude = False
    if auditor_weight > 0.0:
        safe = [
            row for row in rows
            if not row.get("flagged") and row["risk_score"] < hard
            and Fraction(row["price"], 1) <= cap
        ]
        prices = sorted(row["price"] for row in safe)
        exclude = (
            len(safe) >= min_lower
            and len(prices) >= min_lower
            and sum(prices[:min_lower]) <= budget
        )
    for row in rows:
        risk = row["risk_score"]
        flagged = bool(row.get("flagged"))
        row["excluded"] = bool(exclude and (flagged or risk >= hard))
        if row["excluded"]:
            row["w_audit"] = 0.0
        elif auditor_weight <= 0.0:
            row["w_audit"] = 1.0
        else:
            anchor = max(risk, tau + 0.15) if flagged else risk
            if anchor <= tau:
                row["w_audit"] = 1.0
            else:
                excess = (anchor - tau) / max(1.0 - tau, 1e-6)
                row["w_audit"] = max(0.0, 1.0 - auditor_weight * (excess ** 0.7))
    return tau
