"""Topic-swap signal helper for Campaign Auditor (Agent 3).

Same TF-IDF + category-shift + tag-novelty logic as the v1 auditor; kept in a
small module so auditor_signals.py stays under the size limit.
"""

import re
from collections import Counter
from datetime import datetime, timezone

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.prepare_splits import parse_dt

TOPIC_SWAP_POST_COUNT = 5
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


def _chrono(posts):
    decorated = [(_to_dt(p["published_at"]), i, p) for i, p in enumerate(posts)]
    decorated.sort(key=lambda item: (item[0], item[1]))
    return decorated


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
