#!/usr/bin/env python3
"""Merge YouTube collector batches into one deduplicated dataset.

Standard library only.
"""

import argparse
import csv
import gzip
import io
import json
import sys
from collections import Counter
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import collect_youtube as cy  # noqa: E402

OUTPUT_CREATOR_FIELDS = list(cy.CREATOR_FIELDS)
OUTPUT_POST_FIELDS = list(cy.POST_FIELDS)


class MergeError(RuntimeError):
    """Raised when batch inputs are missing or invalid."""


def _completeness(row, fields):
    return sum(1 for field in fields if str(row.get(field, "") or "").strip())


def _timestamp_or_inf(value):
    dt = cy.parse_dt(value)
    if dt is None:
        return float("inf")
    return dt.timestamp()


def _canonical(row, fields):
    return "|".join(str(row.get(field, "") or "") for field in fields)


def load_batch(input_dir):
    input_dir = Path(input_dir)
    creators_path = input_dir / "creators.csv"
    posts_path = input_dir / "posts.csv.gz"
    meta_path = input_dir / "collection_meta.json"
    for required in (creators_path, posts_path, meta_path):
        if not required.exists():
            raise MergeError(f"Missing batch file: {required}")
    with open(creators_path, "r", newline="", encoding="utf-8") as handle:
        creators = list(csv.DictReader(handle))
    with gzip.open(posts_path, "rt", newline="", encoding="utf-8") as handle:
        posts = list(csv.DictReader(handle))
    with open(meta_path, "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    if not isinstance(meta, dict):
        raise MergeError(f"Invalid collection meta: {meta_path}")
    return {
        "input_dir": str(input_dir),
        "creators": creators,
        "posts": posts,
        "meta": meta,
    }


def dedupe_creators(rows):
    """Keep the most complete creator row per channel_id (then earliest created)."""
    best = {}
    for row in rows:
        channel_id = str(row.get("channel_id", "") or "").strip()
        if not channel_id:
            continue
        key = (
            -_completeness(row, OUTPUT_CREATOR_FIELDS),
            _timestamp_or_inf(row.get("channel_created_at")),
            _canonical(row, OUTPUT_CREATOR_FIELDS),
        )
        current = best.get(channel_id)
        if current is None or key < current[0]:
            best[channel_id] = (key, row)
    return {channel_id: item[1] for channel_id, item in best.items()}


def dedupe_posts(rows):
    """Keep the most complete post row per video_id (then earliest published)."""
    best = {}
    for row in rows:
        video_id = str(row.get("video_id", "") or "").strip()
        if not video_id:
            continue
        key = (
            -_completeness(row, OUTPUT_POST_FIELDS),
            _timestamp_or_inf(row.get("published_at")),
            _canonical(row, OUTPUT_POST_FIELDS),
        )
        current = best.get(video_id)
        if current is None or key < current[0]:
            best[video_id] = (key, row)
    return {video_id: item[1] for video_id, item in best.items()}


def merge_batches(input_dirs, output_dir):
    if not input_dirs:
        raise MergeError("At least one --inputs directory is required")
    output_dir = Path(output_dir)
    batches = []
    all_creators = []
    all_posts = []
    combined_drop_reasons = Counter()
    all_queries = []
    seen_queries = set()
    total_input_creators = 0
    total_input_posts = 0

    for input_dir in input_dirs:
        loaded = load_batch(input_dir)
        meta = loaded["meta"]
        batches.append(
            {
                "input_dir": loaded["input_dir"],
                "collection_date": meta.get("collection_date"),
                "total_creators": len(loaded["creators"]),
                "total_posts": len(loaded["posts"]),
                "search_calls": int(meta.get("search_calls", 0) or 0),
                "general_units": int(meta.get("general_units", 0) or 0),
                "quota_caps": meta.get("quota_caps", {}) or {},
            }
        )
        total_input_creators += len(loaded["creators"])
        total_input_posts += len(loaded["posts"])
        all_creators.extend(loaded["creators"])
        all_posts.extend(loaded["posts"])
        combined_drop_reasons.update(meta.get("filter_drop_reasons", {}) or {})
        for query in meta.get("queries", []) or []:
            if query not in seen_queries:
                seen_queries.add(query)
                all_queries.append(query)

    creators_by_id = dedupe_creators(all_creators)
    posts_by_id = dedupe_posts(all_posts)

    posts_by_channel = {}
    for post in posts_by_id.values():
        posts_by_channel.setdefault(str(post.get("channel_id", "") or "").strip(), []).append(post)

    merged_creators = []
    merged_posts = []
    quality_dropped = 0
    for channel_id in sorted(creators_by_id):
        creator = creators_by_id[channel_id]
        channel_posts = posts_by_channel.get(channel_id, [])
        passed, reason = cy.check_quality_gate(channel_posts)
        if not passed:
            quality_dropped += 1
            combined_drop_reasons[reason] += 1
            continue
        ordered_posts = sorted(
            channel_posts,
            key=lambda row: (
                _timestamp_or_inf(row.get("published_at")),
                str(row.get("video_id", "")),
            ),
        )
        creator_row = dict(creator)
        creator_row["valid_posts"] = len(ordered_posts)
        creator_row["first_post_at"] = ordered_posts[0].get("published_at", "")
        creator_row["last_post_at"] = ordered_posts[-1].get("published_at", "")
        merged_creators.append(creator_row)
        merged_posts.extend(ordered_posts)

    merged_posts.sort(
        key=lambda row: (
            str(row.get("channel_id", "")),
            _timestamp_or_inf(row.get("published_at")),
            str(row.get("video_id", "")),
        )
    )
    removed_posts = len(posts_by_id) - len(merged_posts)

    counts_by_domain = {cy.DOMAIN_GAMING: 0, cy.DOMAIN_LIFESTYLE: 0}
    counts_by_band = {band: 0 for band in cy.BAND_ORDER}
    for row in merged_creators:
        domain = row.get("domain")
        if domain in counts_by_domain:
            counts_by_domain[domain] += 1
        band = row.get("subscriber_band")
        if band in counts_by_band:
            counts_by_band[band] += 1

    collection_dates = [
        cy.parse_dt(batch.get("collection_date"))
        for batch in batches
        if batch.get("collection_date")
    ]
    collection_dates = [dt for dt in collection_dates if dt is not None]
    earliest_date = cy.format_utc(min(collection_dates)) if collection_dates else None
    latest_date = cy.format_utc(max(collection_dates)) if collection_dates else None

    combined_search_calls = sum(batch["search_calls"] for batch in batches)
    combined_general_units = sum(batch["general_units"] for batch in batches)
    combined_max_search_calls = sum(
        int((batch.get("quota_caps") or {}).get("max_search_calls") or 0) for batch in batches
    )
    combined_max_units = sum(
        int((batch.get("quota_caps") or {}).get("max_units") or 0) for batch in batches
    )

    meta = {
        "batches": batches,
        "total_creators": len(merged_creators),
        "total_posts": len(merged_posts),
        "counts_by_domain": counts_by_domain,
        "counts_by_subscriber_band": counts_by_band,
        "collection_date_earliest": earliest_date,
        "collection_date_latest": latest_date,
        "combined_quota": {
            "search_calls": combined_search_calls,
            "general_units": combined_general_units,
            "quota_caps": {
                "max_search_calls": combined_max_search_calls,
                "max_units": combined_max_units,
            },
        },
        "search_calls": combined_search_calls,
        "general_units": combined_general_units,
        "queries": all_queries,
        "filter_drop_reasons": dict(sorted(combined_drop_reasons.items())),
        "deduplication": {
            "input_creators": total_input_creators,
            "unique_creators": len(creators_by_id),
            "duplicate_creators_removed": total_input_creators - len(creators_by_id),
            "input_posts": total_input_posts,
            "unique_posts": len(posts_by_id),
            "duplicate_posts_removed": total_input_posts - len(posts_by_id),
            "creators_failed_quality_gate": quality_dropped,
            "posts_removed_by_quality_gate": removed_posts,
        },
    }
    write_outputs(output_dir, merged_creators, merged_posts, meta)
    return meta


def write_outputs(output_dir, creators, posts, meta):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "creators.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_CREATOR_FIELDS)
        writer.writeheader()
        for row in creators:
            writer.writerow({field: row.get(field, "") for field in OUTPUT_CREATOR_FIELDS})

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=OUTPUT_POST_FIELDS)
    writer.writeheader()
    for row in posts:
        writer.writerow({field: row.get(field, "") for field in OUTPUT_POST_FIELDS})
    payload = buffer.getvalue().encode("utf-8")
    # Fixed mtime keeps posts.csv.gz byte-identical across runs.
    with open(output_dir / "posts.csv.gz", "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            gz.write(payload)

    with open(output_dir / "collection_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
        handle.write("\n")


def build_parser():
    parser = argparse.ArgumentParser(description="Merge YouTube collector batches.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Batch directories to merge, in order.")
    parser.add_argument("--output-dir", default="data")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        meta = merge_batches(args.inputs, args.output_dir)
    except (MergeError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Merged {len(meta['batches'])} batches into {args.output_dir}")
    print(f"total_creators: {meta['total_creators']}")
    print(f"total_posts: {meta['total_posts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
