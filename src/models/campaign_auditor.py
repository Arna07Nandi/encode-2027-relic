"""Campaign Auditor (Agent 3): per-draw 3-head Noisy-OR anomaly detector."""

import numpy as np

from src.models.auditor_clean_risk import (
    compute_clean_risk_p90,
    compute_clean_risk_p90_from_raw,
)
from src.models.campaign_auditor_core import (
    _robust_z,
    _sigmoid,
    CampaignAuditorModel as _BaseCampaignAuditorModel,
)
from src.models.auditor_signals import (  # noqa: F401
    AUDITOR_FLAG_COUNT,
    DELETION_FEATURES,
    REASON_ORDER,
    SIGNAL_KEYS,
    SPIKE_FEATURES,
    TOPIC_SWAP_FEATURES,
    deletion_score,
    doc_text,
    fit_vectorizers,
    spike_score,
    topic_swap_score,
)

HEAD_KEYS = {
    "spike": SPIKE_FEATURES,
    "deletion": DELETION_FEATURES,
    "topic_swap": TOPIC_SWAP_FEATURES,
}
CANDIDATE_C = (0.25, 0.5, 1.0)


class CampaignAuditorModel(_BaseCampaignAuditorModel):
    def _raw_features(self, posts_by_creator):
        raw = super()._raw_features(posts_by_creator)
        cache = getattr(self, "_fit_raw_cache", None)
        if cache is not None:
            cache.append(raw)
        return raw

    def fit(self, train_draws):
        self._fit_raw_cache = []
        try:
            super().fit(train_draws)
            cache = self._fit_raw_cache
        finally:
            self._fit_raw_cache = None
        if cache is not None and len(cache) == len(train_draws):
            self.clean_risk_p90 = compute_clean_risk_p90_from_raw(
                self, train_draws, cache
            )
        else:
            self.clean_risk_p90 = compute_clean_risk_p90(self, train_draws)
        return self

    def score_draw(self, draw_posts):
        if self.vectorizers_ is None or self.heads_ is None:
            raise RuntimeError("CampaignAuditorModel is not fitted")
        return self.score_raw(self._raw_features(draw_posts))

    def score_raw(self, raw):
        if self.vectorizers_ is None or self.heads_ is None:
            raise RuntimeError("CampaignAuditorModel is not fitted")
        if not raw:
            return {}
        creators, matrices = self._draw_matrices(raw)
        composite = {
            "spike": _robust_z([raw[cid]["spike"]["spike_score"] for cid in creators]),
            "deletion": _robust_z([raw[cid]["deletion"]["deletion_score"] for cid in creators]),
            "topic_swap": _robust_z([raw[cid]["topic_swap"]["topic_swap_score"] for cid in creators]),
        }
        out = {}
        for pos, cid in enumerate(creators):
            probs = {}
            for name in REASON_ORDER:
                coef, intercept = self.heads_[name]
                probs[name] = _sigmoid(float(np.dot(matrices[name][cid], coef) + intercept))
            risk = 1.0 - (1.0 - probs["spike"]) * (1.0 - probs["deletion"]) * (
                1.0 - probs["topic_swap"]
            )
            out[cid] = {
                "risk_score": float(min(1.0, max(0.0, risk))),
                "flagged": False,
                "primary_reason": "clean",
                "spike_probability": float(probs["spike"]),
                "deletion_probability": float(probs["deletion"]),
                "topic_swap_probability": float(probs["topic_swap"]),
                "head_probabilities": {name: float(probs[name]) for name in REASON_ORDER},
                "spike_score": float(raw[cid]["spike"]["spike_score"]),
                "deletion_score": float(raw[cid]["deletion"]["deletion_score"]),
                "topic_swap_score": float(raw[cid]["topic_swap"]["topic_swap_score"]),
                "engagement_mismatch_score": float(
                    raw[cid]["spike"]["engagement_mismatch_score"]
                ),
                "signal_zscores": {
                    name: float(composite[name][pos]) for name in REASON_ORDER
                },
            }
        ranked = sorted(creators, key=lambda cid: (-out[cid]["risk_score"], cid))
        for cid in ranked[: self.flag_count]:
            out[cid]["flagged"] = True
            probs = out[cid]["head_probabilities"]
            out[cid]["primary_reason"] = max(
                ((probs[name], -pos, name) for pos, name in enumerate(REASON_ORDER))
            )[2]
        return out