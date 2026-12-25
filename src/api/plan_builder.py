"""Payload assembly helpers for grounded campaign plans."""

import math

from src.api.serving_features import iso
from src.models.spending_plan_value import _clip, _value_for


def build_creator_rows(eligible, breakdown, pred, relevance, reasons, evidence, use_auditor):
    rows = []
    for cid in eligible:
        row = breakdown[cid]
        rows.append({
            "creator_id": cid,
            "subscribers": int(row["subscribers"]),
            "price_per_post": int(row["price_per_post"]),
            "posts": int(row["posts"]),
            "expected_views": float(row["expected_views"]),
            "expected_downside_views": float(row["expected_downside_views"]),
            "risk_score": float(row["risk_score"]),
            "flagged": bool(row["flagged"]),
            "primary_reason": reasons[cid],
            "w_audit": float(row["w_audit"]),
            "excluded": bool(row["excluded"]),
            "usual_result": float(pred["usual"][cid]),
            "median_lift": float(pred["y_pred"][cid]),
            "cqr_80_low": float(pred["y_low"][cid]),
            "cqr_80_high": float(pred["y_high"][cid]),
            "delivery_probabilities": [float(x) for x in pred["delivery"][cid]],
            "relevance": float(relevance[cid]),
            "auditor_evidence": evidence.get(cid) if use_auditor else None,
        })
    rows.sort(key=lambda r: (-r["posts"], -r["expected_views"], r["creator_id"]))
    return rows


def build_breakdown(creators, creator_info):
    """Enrich plan rows with channel identity and UI-facing numeric fields."""
    rows = []
    for creator in creators:
        cid = creator["creator_id"]
        info = creator_info.get(cid, {})
        item = dict(creator)
        item.update({
            "title": info.get("title") or cid,
            "domain": info.get("domain") or "",
            "subscriber_band": info.get("subscriber_band") or "",
            "downside_views": float(creator["expected_downside_views"]),
            "p_delivery": [float(x) for x in creator["delivery_probabilities"]],
            "brief_relevance": float(creator["relevance"]),
        })
        rows.append(item)
    return rows


def score_baseline_views(allocations, plan_breakdown, pred, relevance, risk_aversion):
    """Score Most-Followed allocations with the plan's exact value formulas."""
    by_cid = {row["creator_id"]: row for row in plan_breakdown}
    expected, downside = 0.0, 0.0
    for cid, posts in allocations.items():
        plan_row = by_cid.get(cid)
        if plan_row is None or posts <= 0:
            continue
        probs = pred["delivery"][cid]
        usual = float(pred["usual"][cid])
        row = {
            "usual": usual,
            "y_pred": float(pred["y_pred"][cid]),
            "y_low": float(pred["y_low"][cid]),
            "p": probs,
            "w_audit": float(plan_row["w_audit"]),
            "relevance": float(relevance[cid]),
        }
        v_low = max(
            (usual + 1.0) * math.exp(_clip(row["y_low"], -4.0, 3.0)) - 1.0, 0.0
        )
        for k in range(int(posts)):
            expected += _value_for(row, k + 1, risk_aversion)
            downside += v_low * row["p"][k] * row["w_audit"] * row["relevance"]
    return float(expected), float(downside)


def assemble_payload(plan_dt, brief_text, budget_val, domain, risk_aversion, use_auditor,
                     use_trend_boost, plan, violations, baseline, eligible, top_topics,
                     creators, relevance, flagged, scored, evidence, clean_risk_p90,
                     tuning_end):
    return {
        "plan_date": iso(plan_dt),
        "brief_text": brief_text,
        "budget": budget_val,
        "domain": domain,
        "risk_aversion": float(risk_aversion),
        "use_auditor": bool(use_auditor),
        "use_trend_boost": bool(use_trend_boost),
        "total_spend": int(plan["total_spend"]),
        "remaining_budget": budget_val - int(plan["total_spend"]),
        "backed_creators": int(plan["backed_creators"]),
        "mega_creators": int(plan["mega_creators"]),
        "expected_views": float(plan["expected_views"]),
        "expected_downside_views": float(plan["expected_downside_views"]),
        "allocations": dict(plan["allocations"]),
        "violations": violations,
        "n_violations": len(violations),
        "n_eligible_creators": len(eligible),
        "n_top_rising_topics": len(top_topics),
        "top_rising_topics": top_topics,
        "creators": creators,
        "baseline": baseline,
        "brief_relevance": {cid: float(value) for cid, value in relevance.items()},
        "auditor": {
            "enabled": bool(use_auditor),
            "n_scored": len(scored),
            "n_flagged": sum(1 for value in flagged.values() if value),
            "clean_risk_p90": float(clean_risk_p90),
            "n_excluded": sum(1 for row in plan["breakdown"] if row["excluded"]),
            "n_elevated_with_evidence": len(evidence),
        },
        "scope": {
            "excludes": ["final_test", "unseen_creator_ids"],
            "history_cutoff_utc": iso(plan_dt),
            "tuning_end_utc": iso(tuning_end),
        },
        "final_test_locked": True,
    }
