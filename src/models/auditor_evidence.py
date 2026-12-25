"""Deterministic evidence strings from observed posts (no invented values).\"\"\"

import math
from collections import Counter
from datetime import timedelta, timezone

from src.models.auditor_common import (
    MIN_VALID_LIKES_CONTEXT, MIN_VALID_LIKES_CREATOR, MIN_VALID_LIKES_WINDOW,
    REASON_ORDER, SPIKE_WINDOW_DAYS, _chrono, _likes, _median, _views,
    _window_ranges,
)
from src.models.topic_swap_signals import (
    TOPIC_SWAP_POST_COUNT, _informative_tokens, topic_swap_score,
)


def _fmt_dt(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(value, nd=2):
    text = f"{float(value):.{nd}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _spike_evidence(posts):
    chrono = _chrono(posts)
    if len(chrono) < 2:
        return f"Spike: insufficient history (n_posts={len(chrono)}) to test a 14-day window."
    dts, views = [x[0] for x in chrono], [_views(x[2]) for x in chrono]
    likes = [_likes(x[2]) for x in chrono]
    ranges = list(_window_ranges(dts))
    if not ranges:
        for i in range(len(dts)):
            if i > 0 and dts[i] == dts[i - 1]:
                continue
            j = i
            while j < len(dts) and dts[j] < dts[i] + timedelta(days=SPIKE_WINDOW_DAYS):
                j += 1
            if j - i >= 2:
                ranges.append((i, j))
    if not ranges:
        return f"Spike: no 14-day window has 2 or more posts (n_posts={len(dts)})."
    best = None
    for i, j in ranges:
        ctx = list(range(max(0, i - 8), i)) + list(range(j, min(len(dts), j + 8)))
        if len(ctx) < 4:
            ctx = [k for k in range(len(dts)) if k < i or k >= j]
        win_med = _median(views[i:j])
        ctx_med = _median([views[k] for k in ctx]) if ctx else 0.0
        lift = math.log((win_med + 1.0) / (ctx_med + 1.0)) if ctx else 0.0
        if best is None or lift > best[0] + 1e-12:
            best = (lift, i, j, ctx, ctx_med)
    _, i, j, ctx, ctx_med = best
    start = dts[i]
    end = start + timedelta(days=SPIKE_WINDOW_DAYS)
    win_med = _median(views[i:j])
    lift = math.log((win_med + 1.0) / (ctx_med + 1.0)) if ctx else 0.0
    valid = [k for k, value in enumerate(likes) if value >= 5.0]
    win_valid = [k for k in range(i, j) if k in valid]
    ctx_valid = [k for k in ctx if k in valid]
    vpl_text = "VPL lift n/a (insufficient like counts)"
    if (len(valid) >= MIN_VALID_LIKES_CREATOR
            and len(win_valid) >= MIN_VALID_LIKES_WINDOW
            and len(ctx_valid) >= MIN_VALID_LIKES_CONTEXT):
        def vpl(k):
            return math.log1p(views[k]) - math.log1p(likes[k])
        vpl_lift = _median([vpl(k) for k in win_valid]) - _median([vpl(k) for k in ctx_valid])
        vpl_text = f"VPL lift {vpl_lift:+.3f}"
    return (
        f"Spike: 14-day peak window {_fmt_dt(start)} to {_fmt_dt(end)} has {j - i} posts; "
        f"median views {_num(win_med)} vs surrounding context median {_num(ctx_med)} "
        f"({lift:+.3f} log lift); {vpl_text}."
    )


def _deletion_evidence(posts):
    chrono = _chrono(posts)
    if len(chrono) < 2:
        return f"Deletion: insufficient history (n_posts={len(chrono)}) for gap analysis."
    dts = [item[0] for item in chrono]
    gaps = [(dts[i + 1] - dts[i]).total_seconds() / 86400.0 for i in range(len(dts) - 1)]
    idx = 0
    for k in range(1, len(gaps)):
        if gaps[k] > gaps[idx]:
            idx = k
    gap = gaps[idx]
    neighbors = gaps[max(0, idx - 5):idx] + gaps[idx + 1:min(len(gaps), idx + 6)]
    if neighbors:
        local_med = _median(neighbors)
    else:
        others = [g for k, g in enumerate(gaps) if k != idx]
        local_med = _median(others) if others else gap
    multiple = gap / max(local_med, 0.5)
    missing = max(0.0, multiple - 1.0)
    return (
        f"Deletion: largest gap {_fmt_dt(dts[idx])} to {_fmt_dt(dts[idx + 1])} spans "
        f"{gap:.2f} days vs local median cadence gap {local_med:.2f} days "
        f"({multiple:.2f}x, estimated missing-post multiple); estimated missing posts {missing:.2f}."
    )


def _topic_swap_evidence(posts, vectorizer=None, cos_dist=None):
    chrono = _chrono(posts)
    count = TOPIC_SWAP_POST_COUNT
    if len(chrono) < count + 1:
        return (
            f"Topic swap: insufficient history (n_posts={len(chrono)}) to compare "
            f"last {count} posts with earlier posts."
        )
    recent, earlier = [x[2] for x in chrono[-count:]], [x[2] for x in chrono[:-count]]
    if cos_dist is None:
        cos_dist = topic_swap_score(posts, vectorizer=vectorizer)["tfidf_cosine_distance"]
    cos_dist = float(cos_dist)
    cats = [str(p.get("category_id") or "") for p in earlier]
    modal = Counter(cats).most_common(1)
    modal_cat = modal[0][0] if modal else ""
    mismatches = (
        sum(1 for p in recent if str(p.get("category_id") or "") != modal_cat)
        if modal_cat else 0
    )
    rate = mismatches / count
    earlier_tokens = set()
    for post in earlier:
        earlier_tokens |= _informative_tokens(post)
    novel = Counter()
    for post in recent:
        for token in _informative_tokens(post):
            if token not in earlier_tokens:
                novel[token] += 1
    top_novel = [
        token for token, _ in sorted(novel.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    ]
    return (
        f"Topic swap: cosine drift {cos_dist:.3f}; category mismatch {mismatches}/{count} "
        f"(rate {rate:.3f}) on last {count} posts vs modal category {modal_cat or 'n/a'}; "
        f"top novel tags/terms: {', '.join(top_novel) if top_novel else 'none'}."
    )


def build_auditor_evidence(posts, signal=None, head_probs=None, vectorizer=None, cos_dist=None):
    """Return deterministic evidence strings and cards for one creator."""
    signal = signal or {}
    probs = {}
    source = signal.get("head_probabilities") if head_probs is None else head_probs
    if isinstance(source, dict):
        probs = {name: float(source[name]) for name in REASON_ORDER if name in source}
    elif isinstance(source, (list, tuple)) and len(source) == len(REASON_ORDER):
        probs = {name: float(value) for name, value in zip(REASON_ORDER, source)}
    texts = {
        "spike": _spike_evidence(posts),
        "deletion": _deletion_evidence(posts),
        "topic_swap": _topic_swap_evidence(posts, vectorizer=vectorizer, cos_dist=cos_dist),
    }
    cards = [
        {"type": name, "probability": probs.get(name), "evidence": texts[name]}
        for name in REASON_ORDER
    ]
    reason = signal.get("primary_reason")
    if reason not in REASON_ORDER:
        reason = max(probs, key=lambda k: probs[k]) if probs else "clean"
    summary = f"Primary reason: {reason}. " + (
        texts[reason] if reason in texts else texts["spike"]
    )
    return {
        "spike": texts["spike"], "deletion": texts["deletion"],
        "topic_swap": texts["topic_swap"], "cards": cards,
        "summary": summary, "head_probabilities": probs,
    }
