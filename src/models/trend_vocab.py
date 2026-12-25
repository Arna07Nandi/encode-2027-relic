"""Vocabulary extraction helpers for Trend Scout.

Split out of ``trend_features.py`` so both modules stay under the file-size
limit. All tokens are canonicalized before counting.
"""

import bisect
import math
import re
from collections import Counter, defaultdict
from datetime import timedelta

import numpy as np

from src.models.trend_stopwords import (
    DOMAIN_ACRONYMS,
    STOPWORDS,
    canonicalize_topic_token,
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_SMOOTHING = 5.0
_MIN_ELIGIBLE_TOPICS = 40


def _keep_word(word):
    canonical = canonicalize_topic_token(word)
    if word in STOPWORDS or canonical in STOPWORDS:
        return False
    return (
        (len(canonical) >= 3 or canonical in DOMAIN_ACRONYMS)
        and not canonical.isdigit()
    )


def _clean_words(text):
    out = []
    for word in _WORD_RE.findall(str(text).lower()):
        if word in STOPWORDS:
            continue
        canonical = canonicalize_topic_token(word)
        if canonical in STOPWORDS:
            continue
        if not ((len(canonical) >= 3 or canonical in DOMAIN_ACRONYMS) and not canonical.isdigit()):
            continue
        out.append(canonical)
    return out


def _tag_tokens(post):
    tags = post.get("tags")
    if isinstance(tags, str):
        parts = [p for p in re.split(r"[,;|]", tags) if p.strip()]
    elif isinstance(tags, (list, tuple, set)):
        parts = [str(p) for p in tags if str(p).strip()]
    else:
        parts = []
    out = set()
    for part in parts:
        words = _clean_words(part)
        for i, word in enumerate(words):
            out.add(word)
            if i + 1 < len(words):
                out.add(f"{word} {words[i + 1]}")
    return out


def _title_tokens(post):
    words = _clean_words(post.get("title") or "")
    out = set(words)
    out.update(f"{a} {b}" for a, b in zip(words, words[1:]))
    return out


def _tokens(post):
    tagged = _tag_tokens(post)
    return tagged if tagged else _title_tokens(post)


def build_topic_vocab(posts, top_k=60, min_creators=5):
    from src.models.trend_features import TOP_K_DEFAULT, TOP_K_MIN, TOP_K_MAX

    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (TOP_K_MIN <= top_k <= TOP_K_MAX):
        raise ValueError(f"top_k must be an integer in {TOP_K_MIN}..{TOP_K_MAX}")
    if isinstance(min_creators, bool) or not isinstance(min_creators, int) or min_creators < 1:
        raise ValueError("min_creators must be an integer >= 1")
    creators, counts = defaultdict(set), Counter()
    for post in posts:
        cid = str(post.get("channel_id") or "")
        for token in _tokens(post):
            creators[token].add(cid)
            counts[token] += 1
    eligible = [
        (len(cids), counts[token], token)
        for token, cids in creators.items()
        if len(cids) >= min_creators
    ]
    eligible.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [token for _, _, token in eligible[:top_k]]


def _panel_and_counts(index, t, topics, min_eligible=_MIN_ELIGIBLE_TOPICS, need_next=False):
    day = timedelta(days=1)
    empty = {"times": [], "cids": [], "views": [], "lifts": []}

    def bounds(rec, start, end):
        if end <= start:
            return 0, 0
        times = rec["times"]
        return bisect.bisect_left(times, start), bisect.bisect_left(times, end)

    def count(rec, start, end):
        b0, b1 = bounds(rec, start, end)
        return b1 - b0

    ma = 2.0 * math.pi * (t.month - 1) / 12.0
    wa = 2.0 * math.pi * (t.isocalendar()[1] - 1) / 52.0
    base, rows = [], {}
    for token in topics:
        rec = index.get(token) or empty
        p4, p8 = count(rec, t - 28 * day, t), count(rec, t - 56 * day, t - 28 * day)
        base.append((token, p4, p8))
        p12 = count(rec, t - 84 * day, t - 56 * day)
        w = [count(rec, t - 7 * k * day, t - 7 * (k - 1) * day) for k in (1, 2, 3, 4)]
        mean16 = count(rec, t - 112 * day, t) / 4.0
        s4, e4 = bounds(rec, t - 28 * day, t)
        s8, e8 = bounds(rec, t - 56 * day, t - 28 * day)
        c4, c8 = set(rec["cids"][s4:e4]), set(rec["cids"][s8:e8])
        u4, u8 = len(c4), len(c8)
        sr, er = bounds(rec, t - 35 * day, t - 7 * day)
        sp, ep = bounds(rec, t - 63 * day, t - 35 * day)
        rl = [x for x in rec["lifts"][sr:er] if x is not None]
        pl = [x for x in rec["lifts"][sp:ep] if x is not None]
        rv = rec["views"][sr:er]
        lift = float(np.median(rl)) if rl else 0.0
        prev_lift = float(np.median(pl)) if pl else None
        delta = float(lift - prev_lift) if (prev_lift is not None and rl) else 0.0
        log_views = math.log1p(float(np.median(rv))) if rv else 0.0
        growth = (p4 + _SMOOTHING) / (p8 + _SMOOTHING)
        rows[token] = [
            float(p4), float(p8), float(p12), float(growth), math.log(growth),
            float(w[0]), float(w[1]), float(w[2]), float(w[3]),
            (w[0] + w[1] + 2.0) / (w[2] + w[3] + 2.0), p4 / (mean16 + 1.0),
            float(u4), float(u8), (u4 + 2.0) / (u8 + 2.0), p4 / (u4 + 1.0),
            float(len(c4 - c8)), lift, delta, log_views,
            math.sin(ma), math.cos(ma), math.sin(wa), math.cos(wa),
        ]
    eligible = [token for token, p4, p8 in base if p4 >= 3 or p8 >= 3]
    if len(eligible) < min_eligible:
        chosen = set(eligible)
        extras = sorted(
            ((token, p4, p8) for token, p4, p8 in base if token not in chosen),
            key=lambda item: (-(item[1] + item[2]), item[0]),
        )
        for token, _, _ in extras:
            if len(eligible) >= min_eligible:
                break
            eligible.append(token)
    eligible.sort()
    return {
        "eligible_topics": eligible,
        "features": {token: rows[token] for token in eligible},
        "prev_4w": {token: p4 for token, p4, _ in base},
        "prev_8w_to_4w": {token: p8 for token, _, p8 in base},
        "next_4w": {
            token: (count(index.get(token) or empty, t, t + 28 * day) if need_next else 0)
            for token in eligible
        },
    }
