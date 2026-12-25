"""Leak-free cadence and brief relevance helpers for Agent 4."""

import math
from datetime import datetime, timedelta, timezone

from src.data.prepare_splits import parse_dt
from src.features.influencer_features import post_text


def _to_utc(value):
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    parsed = parse_dt(value)
    if parsed is None:
        raise ValueError(f"Invalid datetime value: {value!r}")
    return parsed


def _poisson_sf(lam, k):
    # P(Poisson(lam) >= k)
    if k <= 0:
        return 1.0
    term = math.exp(-lam)
    cumulative = term
    for i in range(1, k):
        term *= lam / i
        cumulative += term
    return max(0.0, min(1.0, 1.0 - cumulative))


def cadence_lambda(post_dates_before_d, plan_date):
    plan_dt = _to_utc(plan_date)
    cutoffs = {
        28: plan_dt - timedelta(days=28),
        56: plan_dt - timedelta(days=56),
        84: plan_dt - timedelta(days=84),
    }
    counts = {28: 0, 56: 0, 84: 0}
    for value in post_dates_before_d:
        dt = _to_utc(value)
        if not (dt < plan_dt):
            continue
        for window in (28, 56, 84):
            if dt >= cutoffs[window]:
                counts[window] += 1
    return max(
        0.50 * counts[28]
        + 0.30 * (counts[56] / 2.0)
        + 0.20 * (counts[84] / 3.0),
        0.1,
    )


def estimate_delivery_probs(post_dates_before_d, plan_date):
    """Return (p1, p2, p3) from posts strictly before plan_date."""
    lam = cadence_lambda(post_dates_before_d, plan_date)
    return (_poisson_sf(lam, 1), _poisson_sf(lam, 2), _poisson_sf(lam, 3))


def _safe_text(value):
    if value is None:
        return ""
    return str(value)


def _creator_doc(posts):
    parts = []
    for post in posts or []:
        if isinstance(post, dict):
            parts.append(post_text(post))
        else:
            parts.append(_safe_text(post))
    return " ".join(part for part in parts if part.strip())


def _cosine_similarity(brief_vec, doc_vec):
    import numpy as np

    brief = np.asarray(brief_vec, dtype=float).ravel()
    doc = np.asarray(doc_vec, dtype=float).ravel()
    denom = float(np.linalg.norm(brief) * np.linalg.norm(doc))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(brief, doc) / denom)


def compute_brief_relevance(creator_posts_before_d, brief_text=None):
    """Return per-creator relevance in [0.5, 1.5]."""
    if isinstance(creator_posts_before_d, dict):
        mapping = creator_posts_before_d
        single = False
    else:
        mapping = {"__creator__": creator_posts_before_d}
        single = True

    if brief_text is None:
        result = {str(cid): 1.0 for cid in mapping}
        return result if not single else 1.0

    from sklearn.feature_extraction.text import TfidfVectorizer

    ids = list(mapping)
    docs = [_creator_doc(mapping[cid]) for cid in ids]
    corpus = [str(brief_text)] + docs
    try:
        matrix = TfidfVectorizer(lowercase=True).fit_transform(corpus)
    except ValueError:
        result = {str(cid): 1.0 for cid in ids}
        return result if not single else 1.0

    brief_vec = matrix[0]
    doc_matrix = matrix[1:]
    values = {}
    for pos, cid in enumerate(ids):
        if not docs[pos].strip():
            values[str(cid)] = 1.0
            continue
        sim = _cosine_similarity(brief_vec.toarray()[0], doc_matrix.toarray()[pos])
        scaled = 0.5 + sim
        scaled = min(1.5, max(0.5, scaled))
        values[str(cid)] = float(scaled)
    if single:
        return values["__creator__"]
    return values