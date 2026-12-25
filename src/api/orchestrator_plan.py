"""Grounded spending-plan mixin for the orchestrator."""

from src.api import grounding
from src.api.plan_builder import (
    assemble_payload, build_breakdown, build_creator_rows, score_baseline_views,
)
from src.api.serving_features import (
    compute_relevance,
    plan_predictions,
    score_baseline,
)
from src.core.constants import validate_spending_plan
from src.eval.baselines import most_followed_baseline
from src.models.spending_plan_milp import solve_spending_plan


class PlanMixin:
    def run_campaign_plan(self, brief_text, budget=1_000_000, plan_date=None, domain=None,
                          risk_aversion=0.35, use_auditor=True, use_trend_boost=True):
        if not isinstance(brief_text, str) or not brief_text.strip():
            raise ValueError("brief_text must be non-empty")
        if isinstance(budget, bool) or not isinstance(budget, (int, float)) or float(budget) <= 0:
            raise ValueError("budget must be > 0")
        budget_val = int(budget) if float(budget).is_integer() else float(budget)
        plan_dt = self.resolve_plan_date(plan_date)
        eligible = self._eligible(plan_dt, domain)
        if len(eligible) < 4:
            raise ValueError("At least 4 eligible creators are required for a spending plan")
        history = self._history(eligible, plan_dt)
        subs = {cid: int(self.creator_subs.get(cid, 0)) for cid in eligible}
        trends = self._top_topics(plan_dt)
        top_topics = trends["top_topics"]
        relevance = compute_relevance(
            history, plan_dt, brief_text, top_topics=top_topics,
            use_trend_boost=bool(use_trend_boost),
        )
        if use_auditor:
            scored, evidence, _ = self._score_auditor(
                eligible, history, demo_altered=False, plan_dt=plan_dt
            )
            risk = {cid: float(scored[cid]["risk_score"]) for cid in eligible}
            flagged = {cid: bool(scored[cid]["flagged"]) for cid in eligible}
            reasons = {cid: scored[cid]["primary_reason"] for cid in eligible}
            weight = 1.0
        else:
            scored, evidence = {}, {}
            risk = {cid: 0.0 for cid in eligible}
            flagged = {cid: False for cid in eligible}
            reasons = {cid: "clean" for cid in eligible}
            weight = 0.0
        pred = plan_predictions(self.plan_model, history, plan_dt, eligible, subs)
        plan = solve_spending_plan(
            eligible, subs, pred["usual"], pred["y_pred"], pred["y_low"], risk,
            pred["delivery"], relevance, flagged=flagged, budget=budget_val,
            risk_aversion=float(risk_aversion), auditor_weight=weight,
            clean_risk_p90=self.clean_risk_p90,
        )
        violations = validate_spending_plan(plan["allocations"], subs, budget=budget_val)
        if violations:
            raise RuntimeError(f"Validated MILP plan has violations: {violations}")
        baseline = score_baseline(
            most_followed_baseline(eligible, subs, budget=budget_val), subs, budget_val
        )
        base_expected, base_downside = score_baseline_views(
            baseline["allocations"], plan["breakdown"], pred, relevance, risk_aversion
        )
        baseline["expected_views"] = base_expected
        baseline["expected_downside_views"] = base_downside
        expected_lift_pct = (
            (float(plan["expected_views"]) - base_expected) / base_expected * 100.0
            if base_expected > 0.0 else 0.0
        )
        breakdown = {row["creator_id"]: row for row in plan["breakdown"]}
        creators = build_creator_rows(
            eligible, breakdown, pred, relevance, reasons, evidence, use_auditor
        )
        payload = assemble_payload(
            plan_dt=plan_dt, brief_text=brief_text, budget_val=budget_val,
            domain=domain, risk_aversion=risk_aversion, use_auditor=use_auditor,
            use_trend_boost=use_trend_boost, plan=plan, violations=violations,
            baseline=baseline, eligible=eligible, top_topics=top_topics,
            creators=creators, relevance=relevance, flagged=flagged, scored=scored,
            evidence=evidence, clean_risk_p90=self.clean_risk_p90,
            tuning_end=self.tuning_end,
        )
        payload["expected_lift_pct"] = float(expected_lift_pct)
        payload["breakdown"] = build_breakdown(creators, self.creator_info)
        payload["memo"] = grounding.generate_grounded_memo(payload)
        return payload
