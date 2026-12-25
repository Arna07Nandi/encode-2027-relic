"""Campaign Auditor scoring and audit API helpers for the orchestrator."""

from src.api.serving_features import iso
from src.eval.baselines import generate_auditor_draws
from src.models.auditor_evidence import build_auditor_evidence


class AuditMixin:
    def _score_auditor(self, eligible, history, demo_altered=False, plan_dt=None):
        key = (iso(plan_dt) if plan_dt is not None else None, bool(demo_altered), tuple(eligible))
        if key in self._audit_cache:
            return self._audit_cache[key]
        if not demo_altered and plan_dt is not None:
            cached = self.date_cache.get(iso(plan_dt))
            if cached and cached.get("auditor"):
                entry = cached["auditor"]
                allowed = set(eligible)
                scored = {
                    cid: entry["scored"][cid] for cid in eligible
                    if cid in entry["scored"]
                }
                evidence = {
                    cid: item for cid, item in entry["evidence"].items()
                    if cid in allowed
                }
                result = (scored, evidence, {})
                self._audit_cache[key] = result
                return result
        if demo_altered:
            if len(eligible) < 10:
                raise ValueError("demo_altered requires at least 10 eligible creators")
            sub_domains = {cid: self.domains.get(cid, "unknown") for cid in eligible}
            draw = generate_auditor_draws(
                history, sub_domains, n_draws=1, sample_size=min(50, len(eligible)), seed=1001
            )[0]
            posts_by_cid = draw["posts_by_creator"]
            altered_types = {
                cid: details.get("type")
                for cid, details in draw.get("alterations", {}).items()
            }
        else:
            posts_by_cid, altered_types = history, {}
        raw = self.auditor._raw_features(posts_by_cid)
        scored = self.auditor.score_raw(raw)
        evidence = {}
        vectorizer = getattr(self.auditor, "vectorizers_", None)
        for cid, item in scored.items():
            if item.get("flagged") or float(item["risk_score"]) >= self.clean_risk_p90:
                raw_ts = raw.get(cid, {}).get("topic_swap", {})
                evidence[cid] = build_auditor_evidence(
                    posts_by_cid.get(cid, []), item, item.get("head_probabilities"),
                    vectorizer=vectorizer, cos_dist=raw_ts.get("tfidf_cosine_distance"),
                )
        result = (scored, evidence, altered_types)
        self._audit_cache[key] = result
        return result

    def run_audit(self, plan_date=None, domain=None, demo_altered=False):
        plan_dt = self.resolve_plan_date(plan_date)
        eligible = self._eligible(plan_dt, domain)
        history = self._history(eligible, plan_dt)
        scored, evidence, altered = self._score_auditor(
            eligible, history, demo_altered=bool(demo_altered), plan_dt=plan_dt
        )
        rows = []
        for cid in sorted(scored, key=lambda c: (-float(scored[c]["risk_score"]), c)):
            item = scored[cid]
            info = self.creator_info.get(cid, {})
            rows.append({
                "creator_id": cid,
                "title": info.get("title") or cid,
                "domain": info.get("domain") or "",
                "risk_score": float(item["risk_score"]),
                "flagged": bool(item["flagged"]),
                "primary_reason": item["primary_reason"],
                "spike_probability": float(item["spike_probability"]),
                "deletion_probability": float(item["deletion_probability"]),
                "topic_swap_probability": float(item["topic_swap_probability"]),
                "signal_scores": {
                    "spike_score": float(item["spike_score"]),
                    "deletion_score": float(item["deletion_score"]),
                    "topic_swap_score": float(item["topic_swap_score"]),
                },
                "altered": cid in altered,
                "alteration_type": altered.get(cid),
                "evidence": evidence.get(cid),
            })
        cards = [
            {
                "creator_id": cid,
                "primary_reason": scored[cid]["primary_reason"],
                "risk_score": float(scored[cid]["risk_score"]),
                "summary": ev["summary"],
                "cards": ev["cards"],
            }
            for cid, ev in sorted(
                evidence.items(), key=lambda kv: (-float(scored[kv[0]]["risk_score"]), kv[0])
            )
        ]
        return {
            "plan_date": iso(plan_dt),
            "demo_altered": bool(demo_altered),
            "n_creators": len(eligible),
            "n_flagged": sum(1 for item in scored.values() if item["flagged"]),
            "n_altered": len(altered),
            "clean_risk_p90": self.clean_risk_p90,
            "creators": rows,
            "evidence_cards": cards,
            "final_test_locked": True,
        }
