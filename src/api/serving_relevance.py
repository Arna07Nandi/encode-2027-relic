"""Fast leak-free brief relevance with modest trend alignment boost."""

from datetime import timedelta

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.features.influencer_features import post_text
from src.models.trend_features import _tokens


def _recent_docs(history, plan_dt):
    start = plan_dt - timedelta(days=28)
    ids = sorted(history)
    docs = []
    for cid in ids:
        posts = history[cid]
        recent = [p for p in posts if p["published_at"] >= start] or posts[-10:]
        docs.append(" ".join(post_text(p) for p in recent if post_text(p)))
    return ids, docs


def compute_relevance(history, plan_dt, brief_text, top_topics=None, use_trend_boost=False):
    ids, docs = _recent_docs(history, plan_dt)
    base = {}
    try:
        matrix = TfidfVectorizer(lowercase=True).fit_transform([str(brief_text)] + docs)
        dots = np.asarray((matrix[1:] @ matrix[0].T).todense()).ravel()
        norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
        brief_norm = float(norms[0])
        for pos, cid in enumerate(ids):
            denom = brief_norm * float(norms[pos + 1])
            sim = float(dots[pos] / denom) if denom > 0.0 else 0.0
            base[cid] = float(min(1.5, max(0.5, 0.5 + sim)))
    except ValueError:
        base = {cid: 1.0 for cid in ids}
    if not use_trend_boost or not top_topics:
        return base
    top = {item["topic"] for item in top_topics}
    start = plan_dt - timedelta(days=28)
    out = {}
    for cid in ids:
        posts = history[cid]
        recent = [p for p in posts if p["published_at"] >= start] or posts
        tokens = set()
        for post in recent:
            tokens |= _tokens(post)
        alignment = len(tokens & top) / len(top) if top else 0.0
        out[cid] = float(min(1.5, max(0.5, base[cid] * (1.0 + 0.15 * alignment))))
    return out
