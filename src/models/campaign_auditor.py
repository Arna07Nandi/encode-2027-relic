"""Campaign Auditor (Agent 3): per-draw 3-head Noisy-OR anomaly detector.

Three separate LogisticRegression heads (spike, deletion, topic_swap) fit on
train-only synthetic draws. Per-draw robust z-scores standardize every feature;
Noisy-OR fuses the three head probabilities. Tuning labels never enter fit().
"""

import math

import numpy as np
from sklearn.linear_model import LogisticRegression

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


def _robust_z(values):
    arr = np.asarray(values, dtype=float)
    med = float(np.median(arr))
    scale = 1.4826 * float(np.median(np.abs(arr - med)))
    if scale < 1e-9:
        std = float(np.std(arr))
        scale = std if std > 1e-9 else 1.0
    return np.clip((arr - med) / scale, -8.0, 8.0)


def _sigmoid(logit):
    logit = max(-60.0, min(60.0, float(logit)))
    return 1.0 / (1.0 + math.exp(-logit))


class CampaignAuditorModel:
    """Per-draw 3-head anomaly detector with Noisy-OR risk fusion."""

    def __init__(self, views_only=False, flag_count=AUDITOR_FLAG_COUNT, random_state=42):
        if isinstance(flag_count, bool) or not isinstance(flag_count, int) or flag_count < 1:
            raise ValueError("flag_count must be an integer >= 1")
        self.views_only = bool(views_only)
        self.flag_count = flag_count
        self.random_state = int(random_state)
        self.vectorizers_ = None
        self.heads_ = None
        self.coef_ = None
        self.intercept_ = 0.0

    def _raw_features(self, posts_by_creator):
        raw = {}
        for raw_cid in sorted(posts_by_creator, key=str):
            cid = str(raw_cid)
            posts = posts_by_creator[raw_cid]
            raw[cid] = {
                "spike": spike_score(posts, views_only=self.views_only),
                "deletion": deletion_score(posts),
                "topic_swap": topic_swap_score(posts, vectorizer=self.vectorizers_),
            }
        return raw

    @staticmethod
    def _draw_matrices(raw):
        creators = sorted(raw)
        matrices = {}
        for head, keys in HEAD_KEYS.items():
            arr = np.asarray(
                [[float(raw[cid][head][key]) for key in keys] for cid in creators],
                dtype=float,
            )
            z = np.empty_like(arr)
            for j in range(len(keys)):
                z[:, j] = _robust_z(arr[:, j])
            matrices[head] = {cid: z[pos] for pos, cid in enumerate(creators)}
        return creators, matrices

    def _fit_head(self, X, y, name):
        if len(set(y)) < 2:
            raise ValueError(f"train draws need both classes for the {name} head")
        kwargs = {"max_iter": 500, "class_weight": "balanced",
                  "random_state": self.random_state}
        X_arr, y_arr = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
        try:
            model = LogisticRegression(alpha=1.0, **kwargs).fit(X_arr, y_arr)
        except TypeError:
            model = LogisticRegression(C=1.0, **kwargs).fit(X_arr, y_arr)
        return model.coef_[0].astype(float), float(model.intercept_[0])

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
        X = {name: [] for name in REASON_ORDER}
        y = {name: [] for name in REASON_ORDER}
        for draw in train_draws:
            raw = self._raw_features(draw["posts_by_creator"])
            if not raw:
                continue
            creators, matrices = self._draw_matrices(raw)
            types = {
                str(cid): (details or {}).get("type")
                for cid, details in draw.get("alterations", {}).items()
            }
            for cid in creators:
                label = types.get(cid)
                for name in REASON_ORDER:
                    X[name].append(matrices[name][cid])
                    y[name].append(1 if label == name else 0)
        self.heads_ = {}
        for name in REASON_ORDER:
            coef, intercept = self._fit_head(X[name], y[name], name)
            self.heads_[name] = (coef, intercept)
        self.coef_ = self.heads_["spike"][0]
        self.intercept_ = self.heads_["spike"][1]
        return self

    def score_draw(self, draw_posts):
        if self.vectorizers_ is None or self.heads_ is None:
            raise RuntimeError("CampaignAuditorModel is not fitted")
        raw = self._raw_features(draw_posts)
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
