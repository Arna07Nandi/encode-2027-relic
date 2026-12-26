"""Shared strict loaders and JSON helpers for Task #15 final_test evaluation."""

import csv
import gzip
import json
from datetime import timezone
from pathlib import Path

from src.data.prepare_splits import load_creators, parse_dt


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_splits(data_dir):
    with open(Path(data_dir) / "splits.json", "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_all_posts(data_dir, start=None, end=None):
    posts = []
    with gzip.open(
        Path(data_dir) / "posts.csv.gz", "rt", newline="", encoding="utf-8"
    ) as handle:
        for row in csv.DictReader(handle):
            dt = parse_dt(row.get("published_at"))
            if dt is None:
                raise ValueError(f"Invalid published_at for post {row.get('video_id')}")
            if start is not None and dt < start:
                continue
            if end is not None and dt >= end:
                continue
            posts.append(
                {
                    "video_id": str(row.get("video_id") or ""),
                    "channel_id": str(row.get("channel_id") or "").strip(),
                    "published_at": dt,
                    "title": str(row.get("title") or ""),
                    "description": str(row.get("description") or ""),
                    "tags": row.get("tags") or "",
                    "category_id": str(row.get("category_id") or ""),
                    "duration": row.get("duration") or "",
                    "view_count": float(row.get("view_count") or 0.0),
                    "like_count": float(row.get("like_count") or 0.0),
                    "comment_count": float(row.get("comment_count") or 0.0),
                }
            )
    posts.sort(key=lambda p: (p["published_at"], p["video_id"], p["channel_id"]))
    return posts


def load_creator_info(data_dir):
    info = {}
    for row in load_creators(data_dir):
        cid = str(row.get("channel_id") or "").strip()
        if not cid:
            continue
        info[cid] = {
            "domain": str(row.get("domain") or "unknown").strip() or "unknown",
            "subscriber_count": int(row.get("subscriber_count") or 0),
            "subscriber_band": str(row.get("subscriber_band") or "unknown").strip()
            or "unknown",
        }
    return info


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"), sort_keys=False)
        handle.write("\n")


def rnd(value, digits=4):
    if value is None:
        return None
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return round(value, digits)
