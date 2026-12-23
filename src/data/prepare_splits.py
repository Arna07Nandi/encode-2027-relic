#!/usr/bin/env python3
"""Deterministic temporal split builder for EnCode 2027 ("Spend It Right").

Standard library only. Follows the hard invariants in AGENTS.md:
- Single metric (viewCount) throughout.
- Final test end is anchored at collection_date - 30 days.
- Final test = 8 weeks ending at anchor; tuning = 8 weeks before final test;
  train = everything before tuning; posts after the anchor are excluded.
- 10% of creators are held out at random (fixed seed) as unseen creators.
- Zero future leakage: a prediction on date t may only use posts published
  before t, and at least 7 days before t.
"""

import argparse
import csv
import gzip
import json
import random
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ANCHOR_OFFSET_DAYS = 30
FINAL_TEST_DAYS = 56
TUNING_DAYS = 56
PLAN_DATE_COUNT = 5
PLAN_DATE_STEP_DAYS = 7
DEFAULT_LAG_DAYS = 7
DEFAULT_WINDOW = 10
ELIGIBLE_MIN_POSTS = 3
ELIGIBLE_WINDOW_DAYS = 28
SHORTS_MAX_SECONDS = 60

SPLIT_TRAIN = "train"
SPLIT_TUNING = "tuning"
SPLIT_FINAL_TEST = "final_test"
SPLIT_EXCLUDED = "excluded_post_anchor"
SPLIT_NAMES = [SPLIT_TRAIN, SPLIT_TUNING, SPLIT_FINAL_TEST, SPLIT_EXCLUDED]

BAND_ORDER = ["<10k", "10k-49,999", "50k-249,999", "250k-999,999", "1M+"]

DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?"
    r"(?:(?P<seconds>\d+(?:\.\d+)?)S)?)?$"
)


class SplitError(RuntimeError):
    """Raised when input data cannot produce valid splits."""


def utc_now():
    return datetime.now(timezone.utc)


def format_utc(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_dt(value):
    if not value:
        return None
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _coerce_dt(value):
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    dt = parse_dt(value)
    if dt is None:
        raise ValueError(f"Invalid datetime value: {value!r}")
    return dt


def _to_number(value):
    if isinstance(value, bool):
        raise ValueError(f"Invalid numeric value: {value!r}")
    if isinstance(value, (int, float)):
        return value
    text = str(value).strip()
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            raise ValueError(f"Invalid numeric value: {value!r}") from None


def parse_duration_seconds(duration):
    if duration is None:
        return None
    match = DURATION_RE.match(str(duration).strip())
    if not match:
        return None
    parts = match.groupdict()
    if not any(value is not None for value in parts.values()):
        return None
    days = int(parts["days"] or 0)
    hours = int(parts["hours"] or 0)
    minutes = int(parts["minutes"] or 0)
    seconds = float(parts["seconds"] or 0)
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def is_short_duration(duration, max_seconds=SHORTS_MAX_SECONDS):
    seconds = parse_duration_seconds(duration)
    return seconds is not None and seconds <= max_seconds


def has_non_ascii(text):
    return any(ord(ch) > 127 for ch in str(text or ""))


def resolve_collection_date(meta):
    """Return (datetime_utc, source_key) from merged or single-batch metadata."""
    for key in ("collection_date_latest", "collection_date"):
        raw = meta.get(key)
        dt = parse_dt(raw)
        if raw and dt is not None:
            return dt, key
    raise SplitError(
        "collection_meta.json must define collection_date_latest or collection_date"
    )


def compute_boundaries(collection_date_dt):
    """Compute exact temporal boundaries anchored at collection_date - 30 days."""
    collection_dt = _coerce_dt(collection_date_dt)
    anchor = collection_dt - timedelta(days=ANCHOR_OFFSET_DAYS)
    final_test_start = anchor - timedelta(days=FINAL_TEST_DAYS)
    tuning_start = final_test_start - timedelta(days=TUNING_DAYS)
    return {
        "anchor": anchor,
        "final_test_start": final_test_start,
        "final_test_end": anchor,
        "tuning_start": tuning_start,
        "tuning_end": final_test_start,
        "train_end": tuning_start,
    }


def build_plan_dates(final_test_start):
    """First day of each of the first 5 weeks of final_test."""
    start = _coerce_dt(final_test_start)
    return [start + timedelta(days=PLAN_DATE_STEP_DAYS * i) for i in range(PLAN_DATE_COUNT)]


def classify_post(published_dt, boundaries):
    """Assign one post timestamp to exactly one temporal split."""
    dt = _coerce_dt(published_dt)
    if dt > boundaries["anchor"]:
        return SPLIT_EXCLUDED
    if dt >= boundaries["final_test_start"]:
        return SPLIT_FINAL_TEST
    if dt >= boundaries["tuning_start"]:
        return SPLIT_TUNING
    return SPLIT_TRAIN


def select_unseen_creators(creator_ids, seed, unseen_ratio):
    """Return (sorted_unseen_ids, sorted_seen_ids) deterministically."""
    if not 0.0 <= float(unseen_ratio) <= 1.0:
        raise SplitError(f"unseen_ratio must be in [0, 1], got {unseen_ratio}")
    ordered = sorted({str(cid).strip() for cid in creator_ids if str(cid).strip()})
    total = len(ordered)
    n_unseen = int(round(float(unseen_ratio) * total))
    n_unseen = max(0, min(total, n_unseen))
    rng = random.Random(seed)
    unseen = sorted(rng.sample(ordered, n_unseen))
    unseen_set = set(unseen)
    seen = [cid for cid in ordered if cid not in unseen_set]
    return unseen, seen


def compute_usual_result(post_dates, post_views, prediction_date, lag_days=DEFAULT_LAG_DAYS, window=DEFAULT_WINDOW):
    """Median viewCount of the latest `window` allowed prior posts.

    Allowed means published_at <= prediction_date - lag_days AND strictly
    before prediction_date. Returns None when fewer than `window` posts exist.
    """
    if window <= 0:
        raise ValueError("window must be positive")
    if lag_days < 0:
        raise ValueError("lag_days must be non-negative")
    dates = [_coerce_dt(value) for value in post_dates]
    views = [_to_number(value) for value in post_views]
    if len(dates) != len(views):
        raise ValueError("post_dates and post_views must have the same length")
    prediction_dt = _coerce_dt(prediction_date)
    cutoff = prediction_dt - timedelta(days=lag_days)
    allowed = []
    for index, (dt, view_count) in enumerate(zip(dates, views)):
        if dt <= cutoff and dt < prediction_dt:
            allowed.append((dt, index, view_count))
    if len(allowed) < window:
        return None
    allowed.sort(key=lambda item: (item[0], item[1]))
    latest_views = [item[2] for item in allowed[-window:]]
    return statistics.median(latest_views)


def count_eligible_creators(
    posts_by_creator,
    prediction_date,
    min_posts=ELIGIBLE_MIN_POSTS,
    window_days=ELIGIBLE_WINDOW_DAYS,
    lag_days=DEFAULT_LAG_DAYS,
):
    """Creators with >= min_posts in (prediction_date - lag - window, prediction_date - lag]."""
    prediction_dt = _coerce_dt(prediction_date)
    cutoff = prediction_dt - timedelta(days=lag_days)
    window_start = cutoff - timedelta(days=window_days)
    eligible = set()
    for channel_id, dates in posts_by_creator.items():
        count = 0
        for value in dates:
            dt = _coerce_dt(value)
            if dt < prediction_dt and dt <= cutoff and dt > window_start:
                count += 1
        if count >= min_posts:
            eligible.add(channel_id)
    return eligible


def compute_split_stats(posts, boundaries, seen_ids, unseen_ids):
    seen_set = set(seen_ids)
    unseen_set = set(unseen_ids)
    buckets = {
        name: {
            "posts": 0,
            "channels": set(),
            "seen_posts": 0,
            "unseen_posts": 0,
            "shorts": 0,
            "non_ascii_titles": 0,
        }
        for name in SPLIT_NAMES
    }
    for post in posts:
        split = classify_post(post["_dt"], boundaries)
        bucket = buckets[split]
        bucket["posts"] += 1
        bucket["channels"].add(post["channel_id"])
        if post["channel_id"] in seen_set:
            bucket["seen_posts"] += 1
        elif post["channel_id"] in unseen_set:
            bucket["unseen_posts"] += 1
        if is_short_duration(post.get("duration")):
            bucket["shorts"] += 1
        if has_non_ascii(post.get("title", "")):
            bucket["non_ascii_titles"] += 1
    result = {}
    for name in SPLIT_NAMES:
        bucket = buckets[name]
        count = bucket["posts"]
        result[name] = {
            "posts": count,
            "creators": len(bucket["channels"]),
            "seen_posts": bucket["seen_posts"],
            "unseen_posts": bucket["unseen_posts"],
            "shorts": bucket["shorts"],
            "shorts_share": round(bucket["shorts"] / count, 6) if count else 0.0,
            "non_ascii_titles": bucket["non_ascii_titles"],
            "non_ascii_title_share": (
                round(bucket["non_ascii_titles"] / count, 6) if count else 0.0
            ),
        }
    return result


def audit_leakage(posts, boundaries, plan_dates, seen_ids, unseen_ids, lag_days=DEFAULT_LAG_DAYS):
    """Count leakage or split-boundary violations. Valid data returns 0."""
    violations = 0
    anchor = boundaries["anchor"]
    test_start = boundaries["final_test_start"]
    tuning_start = boundaries["tuning_start"]
    seen_set = set(seen_ids)
    unseen_set = set(unseen_ids)

    if seen_set & unseen_set:
        violations += len(seen_set & unseen_set)
    if len(set(unseen_ids)) != len(unseen_ids):
        violations += len(unseen_ids) - len(set(unseen_ids))
    if list(unseen_ids) != sorted(unseen_ids):
        violations += 1

    known_channels = seen_set | unseen_set
    for post in posts:
        dt = post["_dt"]
        if post["channel_id"] not in known_channels:
            violations += 1
        if dt > anchor:
            assigned = SPLIT_EXCLUDED
        elif dt >= test_start:
            assigned = SPLIT_FINAL_TEST
        elif dt >= tuning_start:
            assigned = SPLIT_TUNING
        else:
            assigned = SPLIT_TRAIN
        if classify_post(dt, boundaries) != assigned:
            violations += 1
        if dt > anchor and assigned != SPLIT_EXCLUDED:
            violations += 1
        if assigned == SPLIT_TRAIN and dt >= tuning_start:
            violations += 1
        if assigned == SPLIT_TUNING and not (tuning_start <= dt < test_start):
            violations += 1
        if assigned == SPLIT_FINAL_TEST and not (test_start <= dt <= anchor):
            violations += 1

    posts_by_channel = {}
    for post in posts:
        posts_by_channel.setdefault(post["channel_id"], []).append(post)
    for plan_value in plan_dates:
        plan_dt = _coerce_dt(plan_value)
        if not (test_start <= plan_dt <= anchor):
            violations += 1
        cutoff = plan_dt - timedelta(days=lag_days)
        if cutoff >= plan_dt:
            violations += 1
        for channel_posts in posts_by_channel.values():
            all_dates = [item["_dt"] for item in channel_posts]
            all_views = [item["_view_count"] for item in channel_posts]
            base = compute_usual_result(all_dates, all_views, plan_dt, lag_days=lag_days)
            poisoned_views = [
                view * 1_000_000 if dt > cutoff else view
                for dt, view in zip(all_dates, all_views)
            ]
            poisoned = compute_usual_result(all_dates, poisoned_views, plan_dt, lag_days=lag_days)
            if base != poisoned:
                violations += 1
            eligible_base = count_eligible_creators(
                {"c": all_dates}, plan_dt, lag_days=lag_days
            )
            eligible_poisoned = count_eligible_creators(
                {"c": [dt for dt in all_dates if dt <= cutoff]}, plan_dt, lag_days=lag_days
            )
            if eligible_base != eligible_poisoned:
                violations += 1
    return violations


def compute_eligibility(posts_by_channel, plan_dates, seen_ids, unseen_ids):
    seen_set = set(seen_ids)
    unseen_set = set(unseen_ids)
    rows = []
    for plan_dt in plan_dates:
        eligible = count_eligible_creators(posts_by_channel, plan_dt)
        rows.append(
            {
                "plan_date": format_utc(plan_dt),
                "eligible_creators": len(eligible),
                "eligible_seen_creators": len(eligible & seen_set),
                "eligible_unseen_creators": len(eligible & unseen_set),
            }
        )
    return rows


def load_creators(data_dir):
    path = Path(data_dir) / "creators.csv"
    if not path.exists():
        raise SplitError(f"Missing creators file: {path}")
    with open(path, "r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_posts(data_dir):
    path = Path(data_dir) / "posts.csv.gz"
    if not path.exists():
        raise SplitError(f"Missing posts file: {path}")
    with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_meta(data_dir):
    path = Path(data_dir) / "collection_meta.json"
    if not path.exists():
        raise SplitError(f"Missing collection meta file: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    if not isinstance(meta, dict):
        raise SplitError(f"Invalid collection meta: {path}")
    return meta


def _normalize_meta_date(meta, keys):
    for key in keys:
        raw = meta.get(key)
        dt = parse_dt(raw)
        if raw and dt is not None:
            return format_utc(dt)
    return None


def prepare_splits(data_dir, seed=42, unseen_ratio=0.10):
    """Build the splits payload and the DATA_NOTE markdown text."""
    data_dir = Path(data_dir)
    creator_rows = load_creators(data_dir)
    post_rows = load_posts(data_dir)
    meta = load_meta(data_dir)
    if not creator_rows:
        raise SplitError("creators.csv has no rows")

    creators_by_id = {}
    for row in creator_rows:
        channel_id = str(row.get("channel_id") or "").strip()
        if not channel_id:
            continue
        creators_by_id.setdefault(channel_id, row)
    if not creators_by_id:
        raise SplitError("creators.csv has no valid channel_id values")

    collection_dt, collection_source = resolve_collection_date(meta)
    boundaries = compute_boundaries(collection_dt)
    plan_dates = build_plan_dates(boundaries["final_test_start"])

    creator_ids = sorted(creators_by_id)
    unseen_ids, seen_ids = select_unseen_creators(creator_ids, seed, unseen_ratio)

    posts = []
    for row in post_rows:
        published_dt = parse_dt(row.get("published_at"))
        if published_dt is None:
            raise SplitError(f"Post has invalid published_at: {row.get('video_id', '')}")
        posts.append(
            {
                "video_id": str(row.get("video_id") or ""),
                "channel_id": str(row.get("channel_id") or "").strip(),
                "published_at": format_utc(published_dt),
                "_dt": published_dt,
                "_view_count": _to_number(row.get("view_count", 0)),
                "title": row.get("title", ""),
                "duration": row.get("duration", ""),
            }
        )
    posts.sort(key=lambda item: (item["_dt"], item["video_id"], item["channel_id"]))

    leakage = audit_leakage(posts, boundaries, plan_dates, seen_ids, unseen_ids)
    if leakage != 0:
        raise SplitError(f"Leakage audit failed with {leakage} violation(s)")

    split_stats = compute_split_stats(posts, boundaries, seen_ids, unseen_ids)
    posts_by_channel = {}
    for post in posts:
        posts_by_channel.setdefault(post["channel_id"], []).append(post["_dt"])
    eligibility = compute_eligibility(posts_by_channel, plan_dates, seen_ids, unseen_ids)

    domain_counts = Counter()
    band_counter = Counter()
    for row in creators_by_id.values():
        domain_counts[str(row.get("domain") or "unknown")] += 1
        band_counter[str(row.get("subscriber_band") or "unknown")] += 1
    counts_by_domain = dict(sorted(domain_counts.items()))
    counts_by_band = {band: band_counter.get(band, 0) for band in BAND_ORDER}
    for band in sorted(band_counter):
        if band not in counts_by_band:
            counts_by_band[band] = band_counter[band]

    earliest_collection = _normalize_meta_date(
        meta, ("collection_date_earliest", "collection_date")
    )
    latest_collection = _normalize_meta_date(
        meta, ("collection_date_latest", "collection_date")
    ) or format_utc(collection_dt)
    raw_batches = meta.get("batches")
    batch_count = len(raw_batches) if isinstance(raw_batches, list) and raw_batches else 1

    payload = {
        "seed": int(seed),
        "unseen_ratio": float(unseen_ratio),
        "collection_date": format_utc(collection_dt),
        "collection_date_source": collection_source,
        "collection_date_earliest": earliest_collection,
        "collection_date_latest": latest_collection,
        "batch_count": batch_count,
        "anchor_utc": format_utc(boundaries["anchor"]),
        "split_timestamps": {
            "train_end_utc": format_utc(boundaries["train_end"]),
            "tuning_start_utc": format_utc(boundaries["tuning_start"]),
            "tuning_end_utc": format_utc(boundaries["tuning_end"]),
            "final_test_start_utc": format_utc(boundaries["final_test_start"]),
            "final_test_end_utc": format_utc(boundaries["final_test_end"]),
        },
        "split_windows": {
            SPLIT_TRAIN: {"end_exclusive_utc": format_utc(boundaries["train_end"])},
            SPLIT_TUNING: {
                "start_inclusive_utc": format_utc(boundaries["tuning_start"]),
                "end_exclusive_utc": format_utc(boundaries["tuning_end"]),
            },
            SPLIT_FINAL_TEST: {
                "start_inclusive_utc": format_utc(boundaries["final_test_start"]),
                "end_inclusive_utc": format_utc(boundaries["final_test_end"]),
            },
            SPLIT_EXCLUDED: {"start_exclusive_utc": format_utc(boundaries["anchor"])},
        },
        "plan_dates": [format_utc(dt) for dt in plan_dates],
        "unseen_creator_ids": unseen_ids,
        "unseen_creator_count": len(unseen_ids),
        "seen_creator_count": len(seen_ids),
        "total_creators": len(creator_ids),
        "total_posts": len(posts),
        "counts_by_domain": counts_by_domain,
        "counts_by_subscriber_band": counts_by_band,
        "split_post_counts": {name: split_stats[name]["posts"] for name in SPLIT_NAMES},
        "split_stats": split_stats,
        "shorts_max_seconds": SHORTS_MAX_SECONDS,
        "usual_result_rule": {"lag_days": DEFAULT_LAG_DAYS, "window": DEFAULT_WINDOW},
        "eligibility_rule": {
            "min_posts": ELIGIBLE_MIN_POSTS,
            "window_days": ELIGIBLE_WINDOW_DAYS,
            "lag_days": DEFAULT_LAG_DAYS,
        },
        "eligibility_by_plan_date": eligibility,
        "leakage_violations": leakage,
    }
    title_by_id = {
        channel_id: str(row.get("title") or "")
        for channel_id, row in creators_by_id.items()
    }
    note = render_data_note(payload, title_by_id)
    return payload, note


def render_data_note(payload, title_by_id):
    lines = []
    add = lines.append
    timestamps = payload["split_timestamps"]
    split_stats = payload["split_stats"]

    add('# Data Note - EnCode 2027 ("Spend It Right")')
    add("")
    add("Day 3 checkpoint data note. Generated deterministically by "
        "`src/data/prepare_splits.py`.")
    add("")
    add("## 1. Data source")
    add("")
    add("- Source: public YouTube channel and video metadata collected with the "
        "YouTube Data API v3 (search, channels, playlistItems, videos endpoints).")
    add(f"- Collection date (UTC): {payload['collection_date']} "
        f"(source field: `{payload['collection_date_source']}`).")
    add(f"- Collection date window (UTC): {payload['collection_date_earliest']} "
        f"to {payload['collection_date_latest']} across {payload['batch_count']} batch(es).")
    add("- Metric: single target metric `viewCount` throughout.")
    add("")
    add("## 2. Licence and API compliance")
    add("")
    add("- Data is retrieved through the YouTube Data API v3 under the YouTube API "
        "Services Terms of Service and Developer Policies.")
    add("- Only public metadata fields are stored (channel and video titles, "
        "descriptions, tags, durations, timestamps, and public statistics).")
    add("- No video or audio content is downloaded, and no private user data is collected.")
    add("- The API key is read from the environment or a local `.env` file and is never "
        "written to the dataset, logs, or repository.")
    add("- The dataset is used for research and competition work; attribution to YouTube "
        "remains with YouTube and the original creators.")
    add("")
    add("## 3. Dataset size")
    add("")
    add("| Item | Value |")
    add("| --- | --- |")
    add(f"| Creators | {payload['total_creators']} |")
    add(f"| Posts | {payload['total_posts']} |")
    add(f"| Seen creators (train/tuning allowed) | {payload['seen_creator_count']} |")
    add(f"| Unseen creators (held out) | {payload['unseen_creator_count']} |")
    add("")
    add("### Domain breakdown")
    add("")
    add("| Domain | Creators |")
    add("| --- | --- |")
    for domain, count in payload["counts_by_domain"].items():
        add(f"| {domain} | {count} |")
    add("")
    add("### Subscriber band breakdown")
    add("")
    add("| Subscriber band | Creators |")
    add("| --- | --- |")
    for band, count in payload["counts_by_subscriber_band"].items():
        add(f"| {band} | {count} |")
    add("")
    add("## 4. Temporal splits")
    add("")
    add(f"- Anchor (UTC): {payload['anchor_utc']} = latest collection date minus "
        f"{ANCHOR_OFFSET_DAYS} days.")
    add(f"- Final test window (8 weeks): [{timestamps['final_test_start_utc']}, "
        f"{timestamps['final_test_end_utc']}] (inclusive).")
    add(f"- Tuning window (8 weeks): [{timestamps['tuning_start_utc']}, "
        f"{timestamps['tuning_end_utc']}) (start inclusive, end exclusive).")
    add(f"- Train window: strictly before {timestamps['train_end_utc']}.")
    add(f"- Excluded window: strictly after {timestamps['final_test_end_utc']} "
        "(post-anchor posts are never used for training, tuning, or scoring).")
    add("")
    add("| Split | Window (UTC) | Posts | Creators | Seen posts | Unseen posts |")
    add("| --- | --- | --- | --- | --- | --- |")
    add(f"| Train | < {timestamps['train_end_utc']} | {split_stats[SPLIT_TRAIN]['posts']} | "
        f"{split_stats[SPLIT_TRAIN]['creators']} | {split_stats[SPLIT_TRAIN]['seen_posts']} | "
        f"{split_stats[SPLIT_TRAIN]['unseen_posts']} |")
    add(f"| Tuning | [{timestamps['tuning_start_utc']}, {timestamps['tuning_end_utc']}) | "
        f"{split_stats[SPLIT_TUNING]['posts']} | {split_stats[SPLIT_TUNING]['creators']} | "
        f"{split_stats[SPLIT_TUNING]['seen_posts']} | {split_stats[SPLIT_TUNING]['unseen_posts']} |")
    add(f"| Final test | [{timestamps['final_test_start_utc']}, "
        f"{timestamps['final_test_end_utc']}] | {split_stats[SPLIT_FINAL_TEST]['posts']} | "
        f"{split_stats[SPLIT_FINAL_TEST]['creators']} | "
        f"{split_stats[SPLIT_FINAL_TEST]['seen_posts']} | "
        f"{split_stats[SPLIT_FINAL_TEST]['unseen_posts']} |")
    add(f"| Excluded (post-anchor) | > {timestamps['final_test_end_utc']} | "
        f"{split_stats[SPLIT_EXCLUDED]['posts']} | {split_stats[SPLIT_EXCLUDED]['creators']} | "
        f"{split_stats[SPLIT_EXCLUDED]['seen_posts']} | "
        f"{split_stats[SPLIT_EXCLUDED]['unseen_posts']} |")
    add("")
    add("### Evaluation plan dates")
    add("")
    add(f"The first day of each of the first {PLAN_DATE_COUNT} weeks of the final test "
        f"window is locked as a plan date (`test_start + {PLAN_DATE_STEP_DAYS} * i`).")
    add("")
    eligibility_by_date = {
        row["plan_date"]: row for row in payload["eligibility_by_plan_date"]
    }
    for plan_date in payload["plan_dates"]:
        row = eligibility_by_date.get(plan_date, {})
        add(f"- {plan_date}: eligible creators {row.get('eligible_creators', 0)} "
            f"(seen {row.get('eligible_seen_creators', 0)}, "
            f"unseen {row.get('eligible_unseen_creators', 0)})")
    add("")
    add(f"Eligibility rule: a creator needs at least {ELIGIBLE_MIN_POSTS} posts in the "
        f"28 days ending {DEFAULT_LAG_DAYS} days before the plan date. "
        f"`compute_usual_result` uses the median of the latest {DEFAULT_WINDOW} allowed "
        f"posts with a strict {DEFAULT_LAG_DAYS}-day lag.")
    add("")
    add("## 5. Unseen creator holdout")
    add("")
    add(f"- Random seed: {payload['seed']}")
    add(f"- Unseen ratio: {payload['unseen_ratio']}")
    add(f"- Unseen creators: {payload['unseen_creator_count']} of {payload['total_creators']} "
        "(uniformly sampled from the sorted channel_id list with `random.Random(seed)`).")
    add("- Unseen creators are never used in training or tuning. Their posts in train and "
        "tuning windows are tracked as `unseen_posts` in `splits.json` and must be filtered "
        "out when fitting models.")
    add("")
    add("### Complete unseen creator list")
    add("")
    if payload["unseen_creator_ids"]:
        for channel_id in payload["unseen_creator_ids"]:
            title = title_by_id.get(channel_id, "")
            add(f"- `{channel_id}` - {title}" if title else f"- `{channel_id}`")
    else:
        add("- (none)")
    add("")
    add("## 6. Audit results")
    add("")
    add(f"- Leakage violations: {payload['leakage_violations']} (boundary checks plus "
        "future-post poisoning checks for each plan date).")
    add("")
    add("| Split | Shorts (<= 60s) | Shorts share | Non-ASCII titles | Non-ASCII share |")
    add("| --- | --- | --- | --- | --- |")
    for name in SPLIT_NAMES:
        row = split_stats[name]
        add(f"| {name} | {row['shorts']} | {row['shorts_share'] * 100:.2f}% | "
            f"{row['non_ascii_titles']} | {row['non_ascii_title_share'] * 100:.2f}% |")
    add("")
    add("## 7. Known gaps and limitations")
    add("")
    add("- Single-snapshot cumulative views: view counts are cumulative totals from one "
        "snapshot, not an incremental daily time series. Targets are snapshot view counts, "
        "not 28-day view gains.")
    add("- 30-day anchor and 7-day lag rule: the final test ends 30 days before the latest "
        "collection date so outcomes can mature. Predictions may only use posts published "
        "at least 7 days before the prediction date; posts after the anchor are excluded "
        "from training and scoring.")
    add("- Shorts mix: Shorts (duration <= 60 seconds) are included and audited, but the "
        "single `viewCount` metric is not normalized or reweighted by video length or format.")
    add("- Survivor and active-channel bias: channels were kept only with at least 40 valid "
        "posts and at least a 365-day span at collection. Deleted or private videos, "
        "inactive channels, and channels with fewer posts are missing, so active creators "
        "are over-represented.")
    add("")
    return "\n".join(lines)


def write_outputs(output_splits, output_note, payload, note):
    splits_path = Path(output_splits)
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    note_path = Path(output_note)
    note_path.parent.mkdir(parents=True, exist_ok=True)
    with open(note_path, "w", encoding="utf-8") as handle:
        handle.write(note)


def build_parser():
    parser = argparse.ArgumentParser(
        description='Build deterministic temporal splits for EnCode 2027 ("Spend It Right").'
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-splits", default="data/splits.json")
    parser.add_argument("--output-note", default="docs/DATA_NOTE.md")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unseen-ratio", type=float, default=0.10)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        payload, note = prepare_splits(
            args.data_dir, seed=args.seed, unseen_ratio=args.unseen_ratio
        )
        write_outputs(args.output_splits, args.output_note, payload, note)
    except (SplitError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote splits: {args.output_splits}")
    print(f"Wrote data note: {args.output_note}")
    print(f"anchor_utc: {payload['anchor_utc']}")
    print(f"plan_dates: {', '.join(payload['plan_dates'])}")
    print(f"unseen_creators: {payload['unseen_creator_count']}")
    print(f"leakage_violations: {payload['leakage_violations']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
