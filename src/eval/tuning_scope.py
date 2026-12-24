"""Strict tuning-only data loader for Trend Scout / Campaign Auditor.

Streams seen-creator posts published strictly before ``cutoff`` so that the
entire final_test window and unseen_creator_ids never enter memory.
"""

import csv
import gzip
import json
from datetime import timezone
from pathlib import Path

from src.data.prepare_splits import load_creators, parse_dt


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_seen_posts_before(data_dir, cutoff):
    """Return (posts, seen_ids, domains, unseen_count) for posts < cutoff."""
    data_dir = Path(data_dir)
    with open(data_dir / "splits.json", "r", encoding="utf-8") as handle:
        splits = json.load(handle)
    unseen = {str(cid).strip() for cid in splits.get("unseen_creator_ids", [])}
    domains = {}
    for row in load_creators(data_dir):
        cid = str(row.get("channel_id") or "").strip()
        if cid and cid not in unseen:
            domains[cid] = str(row.get("domain") or "").strip() or "unknown"
    seen, posts = set(domains), []
    with gzip.open(data_dir / "posts.csv.gz", "rt", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cid = str(row.get("channel_id") or "").strip()
            if cid not in seen:
                continue
            dt = parse_dt(row.get("published_at"))
            if dt is None:
                raise ValueError(f"Invalid published_at for post {row.get('video_id')}")
            if dt >= cutoff:
                continue
            posts.append({
                "video_id": str(row.get("video_id") or ""), "channel_id": cid,
                "published_at": dt, "title": str(row.get("title") or ""),
                "description": str(row.get("description") or ""),
                "tags": row.get("tags") or "",
                "category_id": str(row.get("category_id") or ""),
                "duration": row.get("duration") or "",
                "view_count": float(row.get("view_count") or 0.0),
                "like_count": float(row.get("like_count") or 0.0),
                "comment_count": float(row.get("comment_count") or 0.0),
            })
    posts.sort(key=lambda p: (p["published_at"], p["video_id"], p["channel_id"]))
    return posts, seen, domains, len(unseen)
