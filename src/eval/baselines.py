"""Appendix baselines and Campaign Auditor stress draws for EnCode 2027.

Campaign Auditor draws alter creators in three deterministic ways (spike,
deletion, topic_swap). The jump baseline uses the leak-free usual result
(median of the latest 10 posts published at least 7 days earlier).
"""

import bisect
import copy
import math
import random
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from statistics import median

import numpy as np

from src.core.constants import (
    DEFAULT_BUDGET,
    MAX_MEGA_CREATORS,
    MAX_POSTS_PER_CREATOR,
    MEGA_SUBSCRIBER_THRESHOLD,
    creator_spend_cap,
    price_per_post,
)
from src.data.prepare_splits import DEFAULT_LAG_DAYS, DEFAULT_WINDOW, parse_dt

SPIKE_MULTIPLIER = 5
SPIKE_WINDOW_DAYS = 14
DELETION_FRACTION = Fraction(1, 3)
TOPIC_SWAP_POST_COUNT = 5
POST_CONTENT_FIELDS = ("title", "description", "tags", "category_id")
ALTERATION_COUNTS = {"spike": 3, "deletion": 3, "topic_swap": 4}
AUDITOR_FLAG_COUNT = 10


def _require_int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _to_utc_dt(value):
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    dt = parse_dt(value)
    if dt is None:
        raise ValueError(f"Invalid datetime value: {value!r}")
    return dt


def _format_utc(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _views_key(post):
    if "view_count" in post:
        return "view_count"
    if "views" in post:
        return "views"
    raise ValueError("Post dict must contain 'view_count' or 'views'")


def _post_views(post):
    key = _views_key(post)
    raw = post[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Post views must be numeric, got {raw!r}")
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Post views must be finite and >= 0, got {raw!r}")
    return raw


def _post_id(post, index):
    video_id = post.get("video_id")
    if video_id is not None and str(video_id):
        return str(video_id)
    return f"post_{index}"


def _normalize_creator_posts(creators_posts, copy_posts=True):
    if not isinstance(creators_posts, Mapping) or not creators_posts:
        raise ValueError("creators_posts must be a non-empty mapping")
    normalized = {}
    for raw_cid in sorted(creators_posts, key=str):
        cid = str(raw_cid)
        if cid in normalized:
            raise ValueError(f"Duplicate creator id after string normalization: {cid}")
        posts = creators_posts[raw_cid]
        if isinstance(posts, (str, bytes)) or not isinstance(posts, Sequence):
            raise ValueError(f"Posts for creator {cid} must be a sequence")
        normalized_posts = []
        for post in posts:
            if not isinstance(post, Mapping):
                raise ValueError(f"Posts for creator {cid} must be mappings")
            if "published_at" not in post:
                raise ValueError(f"Post for creator {cid} is missing 'published_at'")
            _to_utc_dt(post["published_at"])
            _post_views(post)
            if copy_posts:
                normalized_posts.append(copy.deepcopy(dict(post)))
            else:
                normalized_posts.append(post if isinstance(post, dict) else dict(post))
        normalized[cid] = normalized_posts
    return normalized


def _chronological(posts):
    decorated = []
    for index, post in enumerate(posts):
        decorated.append((_to_utc_dt(post["published_at"]), index, post))
    decorated.sort(key=lambda item: (item[0], item[1]))
    return decorated


def usual_result_baseline(train_targets, n_posts):
    """Influencer Intel baseline: predict 0.0 with a constant [q10, q90].

    The interval is computed strictly from the training split's target
    values (linear-interpolated 10th and 90th percentiles). Targets are on
    the natural-log scale (see metrics.compute_target).
    """
    train = np.asarray(train_targets, dtype=float)
    if train.ndim != 1 or train.size == 0:
        raise ValueError("train_targets must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(train)):
        raise ValueError("train_targets must contain only finite numbers")
    if isinstance(n_posts, bool) or not isinstance(n_posts, int) or n_posts < 0:
        raise ValueError(f"n_posts must be an integer >= 0, got {n_posts!r}")
    q_low, q_high = np.quantile(train, [0.10, 0.90])
    predictions = np.zeros(n_posts, dtype=float)
    y_low = np.full(n_posts, float(q_low), dtype=float)
    y_high = np.full(n_posts, float(q_high), dtype=float)
    return {
        "y_pred": predictions,
        "y_low": y_low,
        "y_high": y_high,
        "prediction": 0.0,
        "q10": float(q_low),
        "q90": float(q_high),
        "n_train": int(train.size),
        "n_posts": int(n_posts),
    }


def _normalize_topic_counts(mapping, name):
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{name} must be a mapping of topic -> post count")
    normalized = {}
    for raw_topic, raw_count in mapping.items():
        topic = str(raw_topic)
        if isinstance(raw_count, bool) or not isinstance(raw_count, (int, float)):
            raise ValueError(f"Count for topic {topic} must be numeric, got {raw_count!r}")
        count = float(raw_count)
        if not math.isfinite(count) or count < 0:
            raise ValueError(f"Count for topic {topic} must be finite and >= 0")
        if topic in normalized:
            raise ValueError(f"Duplicate topic after string normalization: {topic}")
        normalized[topic] = count
    return normalized


def last_month_growth_baseline(
    posts_prev_4w_by_topic,
    posts_prev_8w_to_4w_by_topic,
    top_n=10,
):
    """Rank eligible topics by smoothed prior-4-week growth and take top 10.

    Growth = (posts_prev_4w + 5) / (posts_prev_8w_to_4w + 5). Eligible topics
    are the union of keys in both mappings (missing counts default to 0).
    Ties are broken by ascending topic id.
    """
    prev_4w = _normalize_topic_counts(posts_prev_4w_by_topic, "posts_prev_4w_by_topic")
    prev_8w_to_4w = _normalize_topic_counts(
        posts_prev_8w_to_4w_by_topic, "posts_prev_8w_to_4w_by_topic"
    )
    _require_int(top_n, "top_n", 1)
    topics = sorted(set(prev_4w) | set(prev_8w_to_4w))
    scored = []
    for topic in topics:
        growth = (prev_4w.get(topic, 0.0) + 5.0) / (prev_8w_to_4w.get(topic, 0.0) + 5.0)
        scored.append((-growth, topic))
    scored.sort()
    return [topic for _, topic in scored[:top_n]]


def random_trend_baseline(n_eligible_topics, n_picks=10, n_trials=2000, seed=42):
    """Random Trend Scout baseline: expected hits and seeded Monte Carlo.

    Picks ``n_picks`` topics uniformly without replacement. The exact
    hypergeometric expectation is ``n_picks * top_k / n_eligible_topics``
    where ``top_k = ceil(0.20 * N)``; for N=50 and 10 picks this is exactly
    2.0 out of 10. A deterministic seeded Monte Carlo check is included.
    """
    _require_int(n_eligible_topics, "n_eligible_topics", 1)
    _require_int(n_picks, "n_picks", 1)
    _require_int(n_trials, "n_trials", 1)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if n_picks > n_eligible_topics:
        raise ValueError("n_picks cannot exceed n_eligible_topics")
    top_k = (n_eligible_topics + 4) // 5
    expected_hits = (n_picks * top_k) / n_eligible_topics
    rng = random.Random(seed)
    population = list(range(n_eligible_topics))
    total_hits = 0
    for _ in range(n_trials):
        picks = rng.sample(population, n_picks)
        total_hits += sum(1 for pick in picks if pick < top_k)
    return {
        "expected_hits": expected_hits,
        "expected_out_of": n_picks,
        "top_k": top_k,
        "n_eligible_topics": n_eligible_topics,
        "monte_carlo_mean": total_hits / n_trials,
        "monte_carlo_trials": n_trials,
        "seed": seed,
    }


def _normalize_domains(creator_domains, creator_ids):
    if not isinstance(creator_domains, Mapping):
        raise ValueError("creator_domains must be a mapping of creator_id -> domain")
    domains = {}
    for raw_cid, raw_domain in creator_domains.items():
        cid = str(raw_cid)
        if not isinstance(raw_domain, str) or not raw_domain.strip():
            raise ValueError(f"Domain for creator {cid} must be a non-empty string")
        domains[cid] = raw_domain.strip()
    missing = [cid for cid in creator_ids if cid not in domains]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"Missing domains for {len(missing)} creator(s): {preview}")
    return domains


def _spike_window_candidates(posts):
    chrono = _chronological(posts)
    window_delta = timedelta(days=SPIKE_WINDOW_DAYS)
    unique_dates = sorted({dt for dt, _, _ in chrono})
    candidates = []
    for start in unique_dates:
        end = start + window_delta
        count = sum(1 for dt, _, _ in chrono if start <= dt < end)
        if count >= 2:
            candidates.append(start)
    return candidates


def _deletion_geometry(posts):
    chrono = _chronological(posts)
    if len(chrono) < 2:
        return None
    first_dt = chrono[0][0]
    last_dt = chrono[-1][0]
    span = last_dt - first_dt
    if span <= timedelta(0):
        return None
    stretch = span / 3
    return chrono, first_dt, last_dt, span, stretch


def _apply_spike(cid, posts, rng):
    candidates = _spike_window_candidates(posts)
    if not candidates:
        raise ValueError(f"Creator {cid} has no 14-day window containing >= 2 posts")
    start = rng.choice(candidates)
    end = start + timedelta(days=SPIKE_WINDOW_DAYS)
    affected_ids = []
    for index, post in enumerate(posts):
        dt = _to_utc_dt(post["published_at"])
        if start <= dt < end:
            key = _views_key(post)
            posts[index][key] = post[key] * SPIKE_MULTIPLIER
            affected_ids.append(_post_id(post, index))
    return {
        "type": "spike",
        "window_start_utc": _format_utc(start),
        "window_end_utc": _format_utc(end),
        "multiplier": SPIKE_MULTIPLIER,
        "affected_post_ids": affected_ids,
        "affected_count": len(affected_ids),
    }


def _apply_deletion(cid, posts, rng):
    geometry = _deletion_geometry(posts)
    if geometry is None:
        raise ValueError(f"Creator {cid} needs >= 2 posts and a positive history span")
    chrono, first_dt, last_dt, span, stretch = geometry
    latest_start = last_dt - stretch
    candidate_starts = sorted({dt for dt, _, _ in chrono if dt <= latest_start})
    if not candidate_starts:
        candidate_starts = [first_dt]
    start = rng.choice(candidate_starts)
    end = start + stretch
    kept = []
    deleted_ids = []
    for index, post in enumerate(posts):
        dt = _to_utc_dt(post["published_at"])
        if start <= dt <= end:
            deleted_ids.append(_post_id(post, index))
        else:
            kept.append(post)
    if not deleted_ids:
        raise ValueError(f"Deletion for creator {cid} removed no posts")
    return kept, {
        "type": "deletion",
        "window_start_utc": _format_utc(start),
        "window_end_utc": _format_utc(end),
        "history_span_seconds": span.total_seconds(),
        "stretch_seconds": stretch.total_seconds(),
        "deleted_post_ids": deleted_ids,
        "deleted_count": len(deleted_ids),
        "remaining_count": len(kept),
    }


def _apply_topic_swap(cid, posts, domains, donors_by_creator, all_posts, rng):
    if len(posts) < TOPIC_SWAP_POST_COUNT:
        raise ValueError(f"Creator {cid} needs >= {TOPIC_SWAP_POST_COUNT} posts to swap")
    donors = donors_by_creator.get(cid) or []
    if not donors:
        raise ValueError(f"Creator {cid} has no donor in a different domain")
    donor = rng.choice(donors)
    target_last = _chronological(posts)[-TOPIC_SWAP_POST_COUNT:]
    donor_last = _chronological(all_posts[donor])[-TOPIC_SWAP_POST_COUNT:]
    swapped_ids = []
    donor_ids = []
    for target_entry, donor_entry in zip(target_last, donor_last):
        _, target_index, target_post = target_entry
        _, donor_index, donor_post = donor_entry
        for field in POST_CONTENT_FIELDS:
            if field in donor_post:
                target_post[field] = copy.deepcopy(donor_post[field])
            else:
                target_post[field] = None
        swapped_ids.append(_post_id(target_post, target_index))
        donor_ids.append(_post_id(donor_post, donor_index))
    return {
        "type": "topic_swap",
        "donor_creator_id": donor,
        "donor_domain": domains[donor],
        "target_domain": domains[cid],
        "replaced_fields": list(POST_CONTENT_FIELDS),
        "swapped_post_ids": swapped_ids,
        "donor_post_ids": donor_ids,
    }


def generate_auditor_draws(
    creators_posts,
    creator_domains,
    n_draws=20,
    sample_size=50,
    seed=1001,
):
    """Create deterministic Campaign Auditor draws (20 draws x 50 creators).

    Each draw samples ``sample_size`` unique creators and alters exactly 10
    of them: 3 spike, 3 deletion, and 4 topic_swap. Input data is never
    mutated; every draw holds deep copies under ``posts_by_creator``.
    """
    _require_int(n_draws, "n_draws", 1)
    required_alters = sum(ALTERATION_COUNTS.values())
    _require_int(sample_size, "sample_size", required_alters)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    all_posts = _normalize_creator_posts(creators_posts, copy_posts=True)
    all_ids = sorted(all_posts)
    if sample_size > len(all_ids):
        raise ValueError(
            f"sample_size {sample_size} exceeds available creators {len(all_ids)}"
        )
    domains = _normalize_domains(creator_domains, all_ids)

    spike_eligible = {}
    deletion_eligible = {}
    for cid in all_ids:
        spike_eligible[cid] = bool(_spike_window_candidates(all_posts[cid]))
        deletion_eligible[cid] = _deletion_geometry(all_posts[cid]) is not None

    eligible_donors = [cid for cid in all_ids if len(all_posts[cid]) >= TOPIC_SWAP_POST_COUNT]
    donors_by_creator = {}
    for cid in all_ids:
        if len(all_posts[cid]) < TOPIC_SWAP_POST_COUNT:
            donors_by_creator[cid] = []
            continue
        donors_by_creator[cid] = sorted(
            other
            for other in eligible_donors
            if other != cid and domains[other] != domains[cid]
        )

    rng = random.Random(seed)
    draws = []
    for draw_index in range(n_draws):
        sampled = sorted(rng.sample(all_ids, sample_size))
        remaining = set(sampled)

        role_ids = {}
        for role, count in ALTERATION_COUNTS.items():
            if role == "spike":
                candidates = sorted(cid for cid in remaining if spike_eligible[cid])
            elif role == "deletion":
                candidates = sorted(cid for cid in remaining if deletion_eligible[cid])
            else:
                candidates = sorted(cid for cid in remaining if donors_by_creator[cid])
            if len(candidates) < count:
                raise ValueError(
                    f"Draw {draw_index} has only {len(candidates)} {role}-eligible "
                    f"creators; need {count}"
                )
            picked = rng.sample(candidates, count)
            role_ids[role] = picked
            remaining.difference_update(picked)

        draw_posts = {cid: copy.deepcopy(all_posts[cid]) for cid in sampled}
        alterations = {}
        for cid in role_ids["spike"]:
            alterations[cid] = _apply_spike(cid, draw_posts[cid], rng)
        for cid in role_ids["deletion"]:
            kept, details = _apply_deletion(cid, draw_posts[cid], rng)
            draw_posts[cid] = kept
            alterations[cid] = details
        for cid in role_ids["topic_swap"]:
            alterations[cid] = _apply_topic_swap(
                cid, draw_posts[cid], domains, donors_by_creator, all_posts, rng
            )

        alteration_counts = {"spike": 0, "deletion": 0, "topic_swap": 0}
        for details in alterations.values():
            alteration_counts[details["type"]] += 1
        draws.append(
            {
                "draw_index": draw_index,
                "creator_ids": sampled,
                "altered_creator_ids": sorted(alterations),
                "alteration_counts": alteration_counts,
                "alterations": {cid: alterations[cid] for cid in sorted(alterations)},
                "posts_by_creator": draw_posts,
            }
        )
    return draws


def _leak_free_usual_results(dates, views):
    """Usual result per post: median of latest 10 posts >= 7 days earlier.

    Equivalent to prepare_splits.compute_usual_result(dates, views, dates[i],
    lag_days=7, window=10) for every post i, computed in O(n log n).
    Posts with fewer than 10 allowed priors get None.
    """
    usuals = []
    for dt in dates:
        cutoff = dt - timedelta(days=DEFAULT_LAG_DAYS)
        last_index = bisect.bisect_right(dates, cutoff) - 1
        if last_index + 1 < DEFAULT_WINDOW:
            usuals.append(None)
        else:
            window_views = views[last_index - DEFAULT_WINDOW + 1 : last_index + 1]
            usuals.append(float(median(window_views)))
    return usuals


def _creator_jump(posts):
    chrono = _chronological(posts)
    if len(chrono) < 2:
        return 0.0
    dates = [item[0] for item in chrono]
    views = [float(_post_views(item[2])) for item in chrono]
    usuals = _leak_free_usual_results(dates, views)
    best = 0.0
    for i in range(1, len(dates)):
        usual_prev = usuals[i - 1]
        usual_cur = usuals[i]
        if usual_prev is None or usual_cur is None:
            continue
        ratio_prev = views[i - 1] / (usual_prev + 1.0)
        ratio_cur = views[i] / (usual_cur + 1.0)
        score = min(ratio_prev, ratio_cur)
        if score > best:
            best = score
    return float(best)


def auditor_jump_baseline(draw_posts):
    """Flag the 10 creators with the largest leak-free view jump.

    Jump = max over consecutive post pairs (p_{t-1}, p_t) of
    min(views_{t-1} / (usual_{t-1} + 1), views_t / (usual_t + 1)).
    Creators with no consecutive pair where both usual results exist
    (fewer than 10 allowed prior posts) get a jump of 0.0.
    Ties are broken by ascending creator id.
    """
    normalized = _normalize_creator_posts(draw_posts, copy_posts=False)
    ranking = []
    jumps = {}
    for cid in sorted(normalized):
        jump = _creator_jump(normalized[cid])
        jumps[cid] = jump
        ranking.append({"creator_id": cid, "jump": jump})
    ranking.sort(key=lambda row: (-row["jump"], row["creator_id"]))
    flagged = [row["creator_id"] for row in ranking[:AUDITOR_FLAG_COUNT]]
    return {
        "flagged_creator_ids": flagged,
        "flagged_count": len(flagged),
        "creator_count": len(ranking),
        "ranking": ranking,
        "jumps": jumps,
    }


def most_followed_baseline(eligible_creators, creator_subs, budget=DEFAULT_BUDGET):
    """Most-Followed spending baseline from the Appendix rule.

    Sort eligible creators by descending subscriber_count (ties by creator
    id). Pass 1 buys 1 post per creator, skipping anyone who breaks a limit
    (35% per-creator cap, max 3 posts, max 2 backed mega creators) or exceeds
    the remaining budget. If budget remains, repeat passes (up to 3 posts per
    creator) until nothing more fits. Returns {creator_id: posts} for backed
    creators only.
    """
    if not isinstance(creator_subs, Mapping):
        raise ValueError("creator_subs must be a mapping of creator_id -> subscribers")
    if isinstance(eligible_creators, (str, bytes)):
        raise ValueError("eligible_creators must be an iterable of creator ids")
    try:
        raw_eligible = list(eligible_creators)
    except TypeError:
        raise ValueError("eligible_creators must be an iterable of creator ids") from None

    subs = {}
    for raw_cid, raw_subs in creator_subs.items():
        cid = str(raw_cid)
        if cid in subs:
            raise ValueError(f"Duplicate creator id after string normalization: {cid}")
        price_per_post(raw_subs)  # validates integer >= 0
        subs[cid] = raw_subs

    eligible = sorted({str(cid) for cid in raw_eligible}, key=lambda cid: (-subs.get(cid, 0), cid))
    for cid in eligible:
        if cid not in subs:
            raise ValueError(f"Eligible creator {cid} is missing from creator_subs")

    cap = creator_spend_cap(budget)
    budget_exact = Fraction(str(budget))
    ordered = sorted(eligible, key=lambda cid: (-subs[cid], cid))
    prices = {cid: price_per_post(subs[cid]) for cid in ordered}

    allocations = {cid: 0 for cid in ordered}
    spend_by_creator = {cid: 0 for cid in ordered}
    total_spend = 0
    mega_backed = 0

    for _ in range(MAX_POSTS_PER_CREATOR):
        if Fraction(total_spend, 1) >= budget_exact:
            break
        made_purchase = False
        for cid in ordered:
            posts = allocations[cid]
            if posts >= MAX_POSTS_PER_CREATOR:
                continue
            price = prices[cid]
            new_creator_spend = spend_by_creator[cid] + price
            if Fraction(new_creator_spend, 1) > cap:
                continue
            if Fraction(total_spend + price, 1) > budget_exact:
                continue
            is_new_mega = posts == 0 and subs[cid] >= MEGA_SUBSCRIBER_THRESHOLD
            if is_new_mega and mega_backed >= MAX_MEGA_CREATORS:
                continue
            allocations[cid] += 1
            spend_by_creator[cid] = new_creator_spend
            total_spend += price
            if is_new_mega:
                mega_backed += 1
            made_purchase = True
        if not made_purchase:
            break

    return {cid: allocations[cid] for cid in ordered if allocations[cid] > 0}
