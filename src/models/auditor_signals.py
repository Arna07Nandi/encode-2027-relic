"""Zero-PyTorch signal functions for Campaign Auditor (Agent 3).

Spike: 14d window view median vs leave-window-out median, leak-free
usual-result jump, log-view excess; engagement mismatch is auxiliary and is
zeroed with views_only=True. Deletion: inter-post gap geometry. Topic swap:
last 5 posts vs earlier (word + char-wb TF-IDF cosine distance, category
shift weighted by purity, token novelty). Inputs are never mutated.
"""

import bisect
import math
import re
from collections import Counter
from datetime import datetime, timedelta, timezone

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.prepare_splits import DEFAULT_LAG_DAYS, parse_dt

SPIKE_WINDOW_DAYS = 14
TOPIC_SWAP_POST_COUNT = 5
AUDITOR_FLAG_COUNT = 10
DAY_SECONDS = 86400.0
SIGNAL_KEYS = ("spike", "engagement", "deletion", "topic_swap")
REASON_ORDER = ("spike", "deletion", "topic_swap")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "the and for with from this that you your our they them are was were has have "
    "not but all can just video videos shorts short youtube watch like".split()
)


def _to_dt(value):
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    dt = parse_dt(value)
    if dt is None:
        raise ValueError(f"Invalid datetime value: {value!r}")
    return dt


def _views(post):
    raw = post.get("view_count", post.get("views", 0.0))
    try:
        value = float(0.0 if raw is None else raw)
    except (TypeError, ValueError):
        value = 0.0
    return value if math.isfinite(value) and value >= 0.0 else 0.0


def _engagement_total(post):
    total = 0.0
    for key in ("like_count", "comment_count"):
        try:
            value = float(post.get(key) or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        if math.isfinite(value) and value > 0.0:
            total += value
    return total


def _chrono(posts):
    decorated = [(_to_dt(p["published_at"]), i, p) for i, p in enumerate(posts)]
    decorated.sort(key=lambda item: (item[0], item[1]))
    return decorated


def _median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    return 0.5 * (ordered[(n - 1) // 2] + ordered[n // 2])


def _leave_out_median(values, pos_map, removed):
    n = len(values)
    removed = sorted(pos_map[i] for i in removed)
    remaining = n - len(removed)
    if remaining <= 0:
        return 0.0

    def kth(rank):
        idx = rank
        for r in removed:
            if r <= idx:
                idx += 1
            else:
                break
        return values[idx]

    return 0.5 * (kth((remaining - 1) // 2) + kth(remaining // 2))


def _sorted_positions(values):
    ordered = sorted((value, i) for i, value in enumerate(values))
    return [value for value, _ in ordered], {i: pos for pos, (_, i) in enumerate(ordered)}


def _usuals(dts, views):
    usuals = []
    for dt in dts:
        last = bisect.bisect_right(dts, dt - timedelta(days=DEFAULT_LAG_DAYS)) - 1
        usuals.append(_median(views[last - 9:last + 1]) if last + 1 >= 10 else None)
    return usuals


def _window_ranges(dts):
    window = timedelta(days=SPIKE_WINDOW_DAYS)
    ranges, n = [], len(dts)
    for i in range(n):
        if i > 0 and dts[i] == dts[i - 1]:
            continue
        j = i
        while j < n and dts[j] < dts[i] + window:
            j += 1
        if j - i >= 2:
            ranges.append((i, j))
    return ranges


def spike_score(posts, views_only=False):
    """Spike signal from views only; engagement mismatch is auxiliary."""
    chrono = _chrono(posts)
    n = len(chrono)
    out = {
        "spike_score": 0.0, "window_ratio": 0.0, "jump_score": 0.0,
        "log_view_excess": 0.0, "engagement_mismatch_score": 0.0,
        "views_only": bool(views_only), "n_posts": n, "n_windows": 0,
    }
    if n < 2:
        return out
    dts = [item[0] for item in chrono]
    views = [_views(item[2]) for item in chrono]
    sorted_views, view_pos = _sorted_positions(views)
    log_views = [math.log1p(v) for v in views]
    sorted_logs, log_pos = _sorted_positions(log_views)
    ranges = _window_ranges(dts)
    max_ratio = max_excess = 0.0
    for i, j in ranges:
        removed = range(i, j)
        ratio = (_median(views[i:j]) + 1.0) / (
            _leave_out_median(sorted_views, view_pos, removed) + 1.0
        )
        max_ratio = max(max_ratio, ratio)
        excess = sum(log_views[i:j]) / (j - i) - _leave_out_median(
            sorted_logs, log_pos, removed
        )
        max_excess = max(max_excess, excess)
    usuals = _usuals(dts, views)
    jump = 0.0
    for i in range(1, n):
        if usuals[i - 1] is None or usuals[i] is None:
            continue
        jump = max(jump, min(views[i - 1] / (usuals[i - 1] + 1.0),
                             views[i] / (usuals[i] + 1.0)))
    engagement = 0.0
    if not views_only and any(_engagement_total(item[2]) > 0.0 for item in chrono):
        ratios = [
            math.log((_views(item[2]) + 1.0) / (_engagement_total(item[2]) + 1.0))
            for item in chrono
        ]
        sorted_eng, eng_pos = _sorted_positions(ratios)
        for i, j in ranges:
            engagement = max(
                engagement,
                _median(ratios[i:j])
                - _leave_out_median(sorted_eng, eng_pos, range(i, j)),
            )
    out.update({
        "spike_score": float(max(max_ratio, jump) + max(0.0, max_excess)),
        "window_ratio": float(max_ratio), "jump_score": float(jump),
        "log_view_excess": float(max_excess),
        "engagement_mismatch_score": float(max(0.0, engagement)),
        "n_windows": len(ranges),
    })
    return out


def deletion_score(posts):
    """Deletion signal from inter-post gap geometry (dates only)."""
    chrono = _chrono(posts)
    n = len(chrono)
    out = {
        "deletion_score": 0.0, "max_gap_fraction": 0.0, "max_gap_vs_p90": 0.0,
        "max_gap_vs_median": 0.0, "top1_to_top2_gap_ratio": 0.0, "n_posts": n,
    }
    if n < 2:
        return out
    dts = [item[0] for item in chrono]
    gaps = [(dts[i + 1] - dts[i]).total_seconds() for i in range(n - 1)]
    max_gap = max(gaps)
    span = max((dts[-1] - dts[0]).total_seconds(), DAY_SECONDS)
    p90 = float(np.percentile(np.asarray(gaps, dtype=float), 90))
    vs_med = max_gap / max(_median(gaps), DAY_SECONDS)
    vs_p90 = max_gap / max(p90, DAY_SECONDS)
    ordered = sorted(gaps)
    top_ratio = ordered[-1] / max(ordered[-2] if len(ordered) >= 2 else 0.0, DAY_SECONDS)
    out.update({
        "deletion_score": float(
            math.log1p(top_ratio) + 0.5 * math.log1p(vs_med) + 0.3 * math.log1p(vs_p90)
        ),
        "max_gap_fraction": float(max_gap / span),
        "max_gap_vs_p90": float(vs_p90), "max_gap_vs_median": float(vs_med),
        "top1_to_top2_gap_ratio": float(top_ratio),
    })
    return out


def _tags_text(post):
    tags = post.get("tags")
    if isinstance(tags, (list, tuple, set)):
        return " ".join(str(item) for item in tags)
    return str(tags or "")


def doc_text(post):
    title = str(post.get("title") or "")
    desc = str(post.get("description") or "")[:200]
    return f"{title} {_tags_text(post)} {desc}".strip()


def _informative_tokens(post):
    text = f"{post.get('title') or ''} {_tags_text(post)}".lower()
    return {
        w for w in _WORD_RE.findall(text)
        if len(w) >= 3 and not w.isdigit() and w not in _STOP
    }


def fit_vectorizers(docs):
    word = TfidfVectorizer(ngram_range=(1, 2), max_features=1500, sublinear_tf=True)
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=1500, sublinear_tf=True
    )
    word.fit(docs)
    char.fit(docs)
    return {"word": word, "char": char}


def _cosine_distance(vectorizer, recent_docs, earlier_docs):
    a = np.asarray(vectorizer.transform(recent_docs).mean(axis=0)).ravel()
    b = np.asarray(vectorizer.transform(earlier_docs).mean(axis=0)).ravel()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return 1.0
    return float(1.0 - min(1.0, max(0.0, float(a @ b) / (na * nb))))


def topic_swap_score(posts, vectorizer=None):
    """Topic-swap signal: last 5 posts vs earlier posts, dates/text only."""
    count = TOPIC_SWAP_POST_COUNT
    chrono = _chrono(posts)
    n = len(chrono)
    out = {
        "topic_swap_score": 0.0, "tfidf_cosine_distance": 0.0,
        "category_shift": 0.0, "vocab_novelty": 0.0, "n_posts": n,
    }
    if n < count + 1:
        return out
    recent = [item[2] for item in chrono[-count:]]
    earlier = [item[2] for item in chrono[:-count]]
    recent_docs, earlier_docs = [doc_text(p) for p in recent], [doc_text(p) for p in earlier]
    if vectorizer is None:
        docs = [doc for doc in earlier_docs + recent_docs if doc.strip()]
        if not docs:
            return out
        vectorizer = fit_vectorizers(docs)
    elif isinstance(vectorizer, (list, tuple)):
        vectorizer = {"word": vectorizer[0], "char": vectorizer[1]}
    cos_dist = 0.5 * (
        _cosine_distance(vectorizer["word"], recent_docs, earlier_docs)
        + _cosine_distance(vectorizer["char"], recent_docs, earlier_docs)
    )
    earlier_cats = [str(p.get("category_id") or "") for p in earlier]
    modal = Counter(earlier_cats).most_common(1)
    cat_shift = 0.0
    if modal and modal[0][0]:
        modal_cat, modal_count = modal[0]
        mismatches = sum(1 for p in recent if str(p.get("category_id") or "") != modal_cat)
        cat_shift = (modal_count / len(earlier_cats)) * (mismatches / count)
    earlier_tokens, recent_tokens = set(), set()
    for p in earlier:
        earlier_tokens |= _informative_tokens(p)
    for p in recent:
        recent_tokens |= _informative_tokens(p)
    novelty = len(recent_tokens - earlier_tokens) / len(recent_tokens) if recent_tokens else 0.0
    out.update({
        "topic_swap_score": float(0.40 * cos_dist + 0.30 * cat_shift + 0.30 * novelty),
        "tfidf_cosine_distance": float(cos_dist),
        "category_shift": float(cat_shift), "vocab_novelty": float(novelty),
    })
    return out
