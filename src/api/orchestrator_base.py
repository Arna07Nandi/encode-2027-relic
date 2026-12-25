"""Base loader and shared helpers for CampaignOrchestrator."""

import csv
from datetime import datetime, timezone
from pathlib import Path

from src.api.serving_features import eligible_creators, history_before, iso
from src.data.prepare_splits import parse_dt
from src.eval.tuning_scope import load_seen_posts_before
from src.pipeline.artifact_store import (
    CAMPAIGN_AUDITOR, DATE_CACHE, INFLUENCER_PLAN, INFLUENCER_POST,
    TREND_SCOUT, load_joblib, load_manifest, unwrap_influencer,
)


class OrchestratorBase:
    def __init__(self, artifacts_dir=None, data_dir=None):
        root = Path(__file__).resolve().parents[2]
        artifacts_dir = root / "artifacts" if artifacts_dir is None else artifacts_dir
        data_dir = root / "data" if data_dir is None else data_dir
        self.artifacts_dir, self.data_dir = Path(artifacts_dir), Path(data_dir)
        self.manifest = load_manifest(self.artifacts_dir)
        self.tuning_end = parse_dt(self.manifest["tuning_end_utc"])
        self.plan_dates = [parse_dt(item) for item in self.manifest["tuning_plan_dates"]]
        post_payload = load_joblib(self.artifacts_dir / INFLUENCER_POST)
        self.post_model, self.text_vectorizer = unwrap_influencer(post_payload)
        plan_payload = load_joblib(self.artifacts_dir / INFLUENCER_PLAN)
        self.plan_model, _ = unwrap_influencer(plan_payload)
        self.trend_model = load_joblib(self.artifacts_dir / TREND_SCOUT)
        self.auditor = load_joblib(self.artifacts_dir / CAMPAIGN_AUDITOR)
        self.clean_risk_p90 = float(getattr(self.auditor, "clean_risk_p90", 0.55))
        self._trend_cache = {}
        self._audit_cache = {}
        cache_path = self.artifacts_dir / DATE_CACHE
        self.date_cache = load_joblib(cache_path) if cache_path.exists() else {}

        all_posts, seen, domains, unseen_count = load_seen_posts_before(
            self.data_dir, self.tuning_end
        )
        if any(post["published_at"] >= self.tuning_end for post in all_posts):
            raise RuntimeError("final_test leakage in orchestrator history")
        self.seen, self.domains = seen, domains
        self.unseen_count, self.all_posts = unseen_count, all_posts
        self.posts_by_cid = {}
        ordered = sorted(
            all_posts, key=lambda p: (p["published_at"], p["video_id"], p["channel_id"])
        )
        for post in ordered:
            self.posts_by_cid.setdefault(post["channel_id"], []).append(post)
        self.times_by_cid = {
            cid: [post["published_at"] for post in posts]
            for cid, posts in self.posts_by_cid.items()
        }
        self.creator_subs, self.creator_info = {}, {}
        with open(self.data_dir / "creators.csv", "r", newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                cid = str(row.get("channel_id") or "").strip()
                if cid in seen:
                    self.creator_subs[cid] = int(row["subscriber_count"])
                    self.creator_info[cid] = {
                        "title": str(row.get("title") or "").strip(),
                        "domain": self.domains.get(cid) or str(row.get("domain") or "").strip(),
                        "subscriber_band": str(row.get("subscriber_band") or "").strip(),
                    }

    def resolve_plan_date(self, plan_date):
        if plan_date is None or (isinstance(plan_date, str) and not plan_date.strip()):
            return self.plan_dates[-1]
        if isinstance(plan_date, datetime):
            parsed = plan_date
            parsed = parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
            parsed = parsed.astimezone(timezone.utc)
        else:
            text = str(plan_date).strip()
            parsed = parse_dt(text)
            if parsed is None:
                try:
                    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
                    value = datetime.fromisoformat(normalized)
                except ValueError:
                    value = None
                if value is not None:
                    parsed = (
                        value.replace(tzinfo=timezone.utc)
                        if value.tzinfo is None else value.astimezone(timezone.utc)
                    )
        if parsed is not None:
            for date_t in self.plan_dates:
                if date_t == parsed or date_t.date() == parsed.date():
                    return date_t
        allowed = ", ".join(iso(d) for d in self.plan_dates)
        raise ValueError(f"plan_date must match an eligible tuning plan date: {allowed}")

    def _eligible(self, plan_dt, domain=None):
        eligible = eligible_creators(self.times_by_cid, plan_dt)
        if domain is not None and str(domain).strip():
            wanted = str(domain).strip()
            eligible = [cid for cid in eligible if self.domains.get(cid) == wanted]
        if not eligible:
            raise ValueError("No eligible creators (>=3 posts in prior 28d) for this filter")
        return eligible

    def _history(self, eligible, plan_dt):
        return {
            cid: history_before(self.posts_by_cid[cid], self.times_by_cid[cid], plan_dt)
            for cid in eligible
        }

    def _top_topics(self, plan_dt):
        key = iso(plan_dt)
        if key in self._trend_cache:
            return self._trend_cache[key]
        cached = self.date_cache.get(key)
        if cached and cached.get("trend"):
            self._trend_cache[key] = cached["trend"]
            return cached["trend"]
        before = []
        for cid in sorted(self.times_by_cid):
            before.extend(
                history_before(self.posts_by_cid[cid], self.times_by_cid[cid], plan_dt)
            )
        pred = self.trend_model.predict_growth(plan_dt, before)
        ordered = sorted(
            pred["predicted_log_growth"].items(), key=lambda item: (-item[1], item[0])
        )[:10]
        topics = []
        for token, log_growth in ordered:
            counts = pred["counts"].get(token, {})
            topics.append({
                "topic": token,
                "predicted_log_growth": float(log_growth),
                "predicted_growth": float(pred["predicted_growth"][token]),
                "prev_4w": int(counts.get("prev_4w", 0)),
                "prev_8w_to_4w": int(counts.get("prev_8w_to_4w", 0)),
            })
        result = {
            "plan_date": iso(plan_dt),
            "n_eligible_topics": len(pred["eligible_topics"]),
            "top_topics": topics,
        }
        self._trend_cache[key] = result
        return result

    def get_trends(self, plan_date=None):
        return self._top_topics(self.resolve_plan_date(plan_date))
