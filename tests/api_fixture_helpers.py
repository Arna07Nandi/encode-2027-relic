"""Lightweight seen-only fixture data and real artifacts for API tests."""

import csv
import gzip
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.pipeline.train_artifacts import train_artifacts

START = datetime(2025, 1, 6, tzinfo=timezone.utc)
SEEN = 24
WEEKS = 40
N_TOPICS = 40


def _iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _subs(index):
    if index < 2:
        return 1_200_000, "1M+"
    if index < 6:
        return 500_000, "250k-999,999"
    if index < 14:
        return 100_000, "50k-249,999"
    return 20_000, "10k-49,999"


def _creator_row(cid, domain, subs, band, title):
    return {
        "channel_id": cid, "title": title, "domain": domain,
        "subscriber_count": subs, "subscriber_band": band, "video_count": 100,
        "channel_created_at": "2020-01-01T00:00:00Z", "uploads_playlist_id": "UU" + cid,
        "valid_posts": 40, "first_post_at": _iso(START), "last_post_at": _iso(START),
    }


def _post_row(cid, w, index, domain, tags, title, views):
    return {
        "video_id": f"{cid}_v{w:03d}", "channel_id": cid,
        "published_at": _iso(START + timedelta(days=7 * w)),
        "title": title, "description": f"{domain} description {cid} {w}",
        "tags": "|".join(tags), "category_id": "20" if domain == "gaming_tech" else "26",
        "duration": "PT10M", "view_count": views,
        "like_count": 20 + (index + w) % 7, "comment_count": 3,
    }


def make_fixture(base_dir):
    base, data_dir, artifacts_dir = Path(base_dir), Path(base_dir) / "data", Path(base_dir) / "artifacts"
    data_dir.mkdir(parents=True, exist_ok=True)
    seen_ids = [f"UC_FIX_{c:03d}" for c in range(SEEN)]
    unseen_id = "UC_FIX_UNSEEN"
    creators, posts = [], []
    for c in range(SEEN):
        cid = seen_ids[c]
        domain = "gaming_tech" if c % 2 == 0 else "lifestyle"
        words = "console gaming headset review" if c % 2 == 0 else "makeup skincare routine haul"
        subs, band = _subs(c)
        creators.append(_creator_row(cid, domain, subs, band, f"Fixture {cid}"))
        for w in range(WEEKS):
            tags = [f"topic{((w * 3 + j + c) % N_TOPICS):02d}" for j in range(4)]
            title = f"{words} {cid} week {w} topic{((w * 2 + c) % N_TOPICS):02d}"
            views = float(1000 + 10 * c + 40 * w + 50 * (w % 5))
            posts.append(_post_row(cid, w, c, domain, tags, title, views))
    creators.append(_creator_row(unseen_id, "lifestyle", 50000, "50k-249,999", "Unseen"))
    for w in range(2):
        posts.append(_post_row(
            unseen_id, w, 0, "lifestyle", ["topic00", "hidden"], "unseen hidden", 99999.0
        ))
    with open(data_dir / "creators.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(creators[0].keys()))
        writer.writeheader()
        writer.writerows(creators)
    with gzip.open(data_dir / "posts.csv.gz", "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(posts[0].keys()))
        writer.writeheader()
        writer.writerows(posts)
    train_end = START + timedelta(days=224)
    tuning_end = START + timedelta(days=280)
    splits = {
        "split_timestamps": {
            "train_end_utc": _iso(train_end),
            "tuning_start_utc": _iso(train_end),
            "tuning_end_utc": _iso(tuning_end),
            "final_test_start_utc": _iso(tuning_end),
            "final_test_end_utc": _iso(tuning_end + timedelta(days=56)),
        },
        "unseen_creator_ids": [unseen_id],
        "unseen_creator_count": 1,
        "seen_creator_count": SEEN,
    }
    with open(data_dir / "splits.json", "w", encoding="utf-8") as handle:
        json.dump(splits, handle)
    manifest = train_artifacts(data_dir, artifacts_dir)
    return {
        "data_dir": str(data_dir), "artifacts_dir": str(artifacts_dir),
        "manifest": manifest, "first_seen": seen_ids[0], "unseen_id": unseen_id,
    }
