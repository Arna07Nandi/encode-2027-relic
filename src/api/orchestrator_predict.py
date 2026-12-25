"""Influencer Intel creator prediction mixin for the orchestrator."""

from src.api.serving_features import history_before, iso, predict_single


class PredictMixin:
    def predict_creator(self, channel_id, mode="plan", plan_date=None, post=None):
        cid = str(channel_id)
        if cid not in self.times_by_cid:
            raise LookupError(f"Creator {cid} is not a seen creator with history")
        if mode not in ("post", "plan"):
            raise ValueError("mode must be 'post' or 'plan'")
        plan_dt = self.resolve_plan_date(plan_date)
        history = history_before(self.posts_by_cid[cid], self.times_by_cid[cid], plan_dt)
        model = self.post_model if mode == "post" else self.plan_model
        result = predict_single(
            model, self.text_vectorizer, history, plan_dt, cid, mode, post=post
        )
        result.update({
            "channel_id": cid,
            "mode": mode,
            "plan_date": iso(plan_dt),
            "final_test_locked": True,
        })
        return result
