"""Leak-free clean risk floor for the Campaign Auditor."""

import math

import numpy as np

from src.models.auditor_signals import REASON_ORDER


def _sigmoid(logit):
    logit = max(-60.0, min(60.0, float(logit)))
    return 1.0 / (1.0 + math.exp(-logit))


def _risks_from_raw(model, raw):
    if not raw:
        return {}
    creators, matrices = model._draw_matrices(raw)
    out = {}
    for cid in creators:
        risk = 1.0
        for name in REASON_ORDER:
            coef, intercept = model.heads_[name]
            prob = _sigmoid(float(np.dot(matrices[name][cid], coef) + intercept))
            risk *= (1.0 - prob)
        out[cid] = 1.0 - risk
    return out


def _draw_risks(model, posts_by_creator):
    return _risks_from_raw(model, model._raw_features(posts_by_creator))


def _p90_from_scored(scored_draws, train_draws):
    values = []
    for draw, scored in zip(train_draws, scored_draws):
        altered = {
            str(cid)
            for cid in draw.get("altered_creator_ids", list(draw.get("alterations", {})))
        }
        for cid, risk in scored.items():
            if cid not in altered:
                values.append(float(risk))
    if not values:
        return 0.55
    p90 = float(np.percentile(np.asarray(values, dtype=float), 90))
    return max(0.40, min(0.70, p90))


def compute_clean_risk_p90(model, train_draws):
    """Return clean-creator risk p90 from train draws, clamped [0.40, 0.70]."""
    scored = [_draw_risks(model, draw["posts_by_creator"]) for draw in train_draws]
    return _p90_from_scored(scored, train_draws)


def compute_clean_risk_p90_from_raw(model, train_draws, raw_list):
    """Same as compute_clean_risk_p90 using already computed fit raw features."""
    scored = [_risks_from_raw(model, raw) for raw in raw_list]
    return _p90_from_scored(scored, train_draws)
