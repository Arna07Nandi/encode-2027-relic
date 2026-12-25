"""Value helpers for the MILP spending plan."""

import math


def _clip(value, low, high):
    return max(low, min(high, float(value)))


def _value_for(row, k, risk_aversion):
    if row["w_audit"] <= 0.0:
        return 0.0
    usual = row["usual"]
    yp = _clip(row["y_pred"], -3.0, 3.0)
    yl = _clip(row["y_low"], -4.0, 3.0)
    v_med = max((usual + 1.0) * math.exp(yp) - 1.0, 0.0)
    v_low = max((usual + 1.0) * math.exp(yl) - 1.0, 0.0)
    v_risk = (1.0 - risk_aversion) * v_med + risk_aversion * v_low
    return float(v_risk * row["p"][k - 1] * row["w_audit"] * row["relevance"])
