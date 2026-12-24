"""Campaign Auditor (Agent 3): per-draw calibrated 3-signal anomaly detector.

Re-exports spike_score, deletion_score, topic_swap_score from
auditor_signals.py. Signals are robustly z-scored per draw (median + MAD) and
combined with a lightweight LogisticRegression fitted on separate train-only
draws (distinct seed); tuning draw labels are never touched by fit().
"""

import math

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.models.auditor_signals import (  # noqa: F401
    AUDITOR_FLAG_COUNT,
    REASON_ORDER,
    SIGNAL_KEYS,
    deletion_score,
    doc_text,
    fit_vectorizers,
    spike_score,
    topic_swap_score,
)


def _robust_z(values):
    arr = np.asarray(values, dtype=float)
    med = float(np.median(arr))
    scale = 1.4826 * float(np.median(np.abs(arr - med)))
    if scale < 1e-9:
        std = float(np.std(arr))
        scale = std if std > 1e-9 else 1.0
    return np.clip((arr - med) / scale, -8.0, 8.0)


class CampaignAuditorModel:
    """Per-draw calibrated 3-signal anomaly detector (Logistic combiner)."""

    def __init__(self, views_only=False, flag_count=AUDITOR_FLAG_COUNT, random_state=42):
        if isinstance(flag_count, bool) or not isinstance(flag_count, int) or flag_count < 1:
            raise ValueError("flag_count must be an integer >= 1")
        self.views_only = bool(views_only)
        self.flag_count = flag_count
        self.random_state = int(random_state)
        self.vectorizers_ = None
        self.coef_ = None
        self.intercept_ = 0.0

    def _raw_features(self, posts_by_creator):
        raw = {}
        for raw_cid in sorted(posts_by_creator, key=str):
            cid = str(raw_cid)
            posts = posts_by_creator[raw_cid]
            spike = spike_score(posts, views_only=self.views_only)
            deletion = deletion_score(posts)
            swap = topic_swap_score(posts, vectorizer=self.vectorizers_)
            raw[cid] = {
                "spike": spike["spike_score"],
                "engagement": spike["engagement_mismatch_score"],
                "deletion": deletion["deletion_score"],
                "topic_swap": swap["topic_swap_score"],
            }
        return raw

    @staticmethod
    def _standardize(raw):
        creators = list(raw)
        z_by_key = {
            key: _robust_z([raw[cid][key] for cid in creators]) for key in SIGNAL_KEYS
        }
        return {
            cid: [float(z_by_key[key][pos]) for key in SIGNAL_KEYS]
            for pos, cid in enumerate(creators)
        }

    def fit(self, train_draws):
        if not train_draws:
            raise ValueError("train_draws must be a non-empty sequence")
        docs = []
        for draw in train_draws:
            for cid in sorted(draw["posts_by_creator"]):
                docs.extend(doc_text(p) for p in draw["posts_by_creator"][cid])
        docs = [doc for doc in docs if doc.strip()]
        if not docs:
            raise ValueError("train_draws have no usable text documents")
        stride = max(1, len(docs) // 3000)
        self.vectorizers_ = fit_vectorizers(docs[::stride][:3000])
        X, y = [], []
        for draw in train_draws:
            raw = self._raw_features(draw["posts_by_creator"])
            z = self._standardize(raw)
            altered = {str(cid) for cid in draw.get("altered_creator_ids", [])}
            for cid in sorted(raw):
                X.append(z[cid])
                y.append(1 if cid in altered else 0)
        if len(set(y)) < 2:
            raise ValueError("train draws must contain both altered and clean creators")
        kwargs = {"max_iter": 500, "class_weight": "balanced", "random_state": self.random_state}
        X_arr, y_arr = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
        try:
            model = LogisticRegression(alpha=1.0, **kwargs).fit(X_arr, y_arr)
        except TypeError:
            model = LogisticRegression(C=1.0, **kwargs).fit(X_arr, y_arr)
        self.coef_ = model.coef_[0].astype(float)
        self.intercept_ = float(model.intercept_[0])
        return self

    def score_draw(self, draw_posts):
        if self.vectorizers_ is None or self.coef_ is None:
            raise RuntimeError("CampaignAuditorModel is not fitted")
        raw = self._raw_features(draw_posts)
        if not raw:
            return {}
        creators = sorted(raw)
        z = self._standardize(raw)
        out = {}
        for cid in creators:
            logit = max(-60.0, min(60.0, float(np.dot(z[cid], self.coef_) + self.intercept_)))
            out[cid] = {
                "risk_score": float(1.0 / (1.0 + math.exp(-logit))),
                "flagged": False,
                "primary_reason": "clean",
                "spike_score": float(raw[cid]["spike"]),
                "deletion_score": float(raw[cid]["deletion"]),
                "topic_swap_score": float(raw[cid]["topic_swap"]),
                "engagement_mismatch_score": float(raw[cid]["engagement"]),
                "signal_zscores": {
                    key: float(z[cid][pos]) for pos, key in enumerate(SIGNAL_KEYS)
                },
            }
        ranked = sorted(creators, key=lambda cid: (-out[cid]["risk_score"], cid))
        for cid in ranked[: self.flag_count]:
            out[cid]["flagged"] = True
            zs = out[cid]["signal_zscores"]
            out[cid]["primary_reason"] = max(
                ((zs[key], -pos, key) for pos, key in enumerate(REASON_ORDER))
            )[2]
        return out
