import csv
import gzip
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DATA = REPO_ROOT / "src" / "data"
if str(SRC_DATA) not in sys.path:
    sys.path.insert(0, str(SRC_DATA))

import collect_youtube as cy  # noqa: E402
import merge_youtube_batches as my  # noqa: E402


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_creator(channel_id, domain, subs, band, created_at, title=None):
    row = {field: "" for field in cy.CREATOR_FIELDS}
    row.update(
        {
            "channel_id": channel_id,
            "title": title if title is not None else f"Title {channel_id}",
            "domain": domain,
            "subscriber_count": str(subs) if subs != "" else "",
            "subscriber_band": band,
            "video_count": "100",
            "channel_created_at": created_at,
            "uploads_playlist_id": "UU" + channel_id if created_at else "",
            "valid_posts": "40" if created_at else "",
            "first_post_at": created_at,
            "last_post_at": created_at,
        }
    )
    return row


def make_post(video_id, channel_id, published_at, title=None):
    row = {field: "" for field in cy.POST_FIELDS}
    row.update(
        {
            "video_id": video_id,
            "channel_id": channel_id,
            "published_at": published_at,
            "title": title if title is not None else f"Video {video_id}",
            "description": f"Description {video_id}",
            "tags": "tagA|tagB",
            "category_id": "20",
            "duration": "PT5M",
            "view_count": "1000",
            "like_count": "10",
            "comment_count": "1",
        }
    )
    return row


def write_batch(batch_dir, creators, posts, meta):
    batch_dir.mkdir(parents=True, exist_ok=True)
    with open(batch_dir / "creators.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cy.CREATOR_FIELDS)
        writer.writeheader()
        for row in creators:
            writer.writerow(row)
    with gzip.open(batch_dir / "posts.csv.gz", "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cy.POST_FIELDS)
        writer.writeheader()
        for row in posts:
            writer.writerow(row)
    with open(batch_dir / "collection_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)


def test_deterministic_batch_merge_and_deduplication(tmp_path):
    now = datetime(2026, 12, 23, tzinfo=timezone.utc)
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    old_channel = iso(now - timedelta(days=800))

    c1_batch1 = make_creator("C1", "gaming_tech", 120000, "50k-249,999", old_channel, title="")
    c1_dup = make_creator("C1", "gaming_tech", "", "", "")
    c1_dup["domain"] = "gaming_tech"
    c1_batch2 = make_creator("C1", "gaming_tech", 120000, "50k-249,999", old_channel, title="C1 merged")
    c_fail = make_creator("C_fail", "gaming_tech", 15000, "10k-49,999", old_channel)
    c3 = make_creator("C3", "lifestyle", 30000, "10k-49,999", old_channel, title="Title C3")

    c1_batch1_posts = [
        make_post(f"C1_v{i:02d}", "C1", iso(start + timedelta(days=i * 10)))
        for i in range(40)
    ]
    c1_batch1_posts[1]["title"] = ""  # batch2 copy is more complete
    c_fail_posts = [
        make_post(f"CF_v{i:02d}", "C_fail", iso(start + timedelta(days=i * 10)))
        for i in range(39)
    ]
    c1_batch2_posts = [
        make_post(f"C1_v{i:02d}", "C1", iso(start + timedelta(days=i * 10)))
        for i in range(5)
    ]
    c1_batch2_posts[1]["title"] = "Better title"
    c1_batch2_posts[2]["title"] = ""  # batch1 copy is more complete
    c1_batch2_posts.extend(
        make_post(f"C1_v{i:02d}", "C1", iso(start + timedelta(days=i * 10)))
        for i in range(40, 45)
    )
    c3_posts = [
        make_post(f"C3_v{i:02d}", "C3", iso(start + timedelta(days=i * 12)))
        for i in range(45)
    ]

    batch1_meta = {
        "collection_date": "2026-12-20T00:00:00Z",
        "queries": ["q1", "q2"],
        "search_calls": 45,
        "general_units": 6445,
        "quota_caps": {"max_search_calls": 45, "max_units": 9000},
        "filter_drop_reasons": {"too_new": 2},
    }
    batch2_meta = {
        "collection_date": "2026-12-22T00:00:00Z",
        "queries": ["q2", "q3"],
        "search_calls": 35,
        "general_units": 3555,
        "quota_caps": {"max_search_calls": 35, "max_units": 4000},
        "filter_drop_reasons": {"hidden_subscribers": 1},
    }
    batch1_dir = tmp_path / "batch1"
    batch2_dir = tmp_path / "batch2"
    write_batch(
        batch1_dir,
        [c1_batch1, c1_dup, c_fail],
        c1_batch1_posts + c_fail_posts,
        batch1_meta,
    )
    write_batch(batch2_dir, [c1_batch2, c3], c1_batch2_posts + c3_posts, batch2_meta)

    out1 = tmp_path / "merged1"
    out2 = tmp_path / "merged2"
    args = ["--inputs", str(batch1_dir), str(batch2_dir)]
    assert my.main(args + ["--output-dir", str(out1)]) == 0
    assert my.main(args + ["--output-dir", str(out2)]) == 0

    for name in ("creators.csv", "posts.csv.gz", "collection_meta.json"):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()

    with open(out1 / "creators.csv", newline="", encoding="utf-8") as handle:
        creators = {row["channel_id"]: row for row in csv.DictReader(handle)}
    assert set(creators) == {"C1", "C3"}
    assert creators["C1"]["title"] == "C1 merged"
    assert creators["C1"]["valid_posts"] == "45"
    assert creators["C1"]["first_post_at"] == iso(start)
    assert creators["C1"]["last_post_at"] == iso(start + timedelta(days=440))
    assert creators["C3"]["valid_posts"] == "45"

    with gzip.open(out1 / "posts.csv.gz", "rt", newline="", encoding="utf-8") as handle:
        posts = {row["video_id"]: row for row in csv.DictReader(handle)}
    assert len(posts) == 90
    assert posts["C1_v01"]["title"] == "Better title"
    assert posts["C1_v02"]["title"] == "Video C1_v02"
    assert "CF_v00" not in posts

    with open(out1 / "collection_meta.json", encoding="utf-8") as handle:
        meta = json.load(handle)
    assert len(meta["batches"]) == 2
    assert meta["total_creators"] == 2
    assert meta["total_posts"] == 90
    assert meta["counts_by_domain"] == {"gaming_tech": 1, "lifestyle": 1}
    assert meta["counts_by_subscriber_band"] == {
        "<10k": 0,
        "10k-49,999": 1,
        "50k-249,999": 1,
        "250k-999,999": 0,
        "1M+": 0,
    }
    assert meta["collection_date_earliest"] == "2026-12-20T00:00:00Z"
    assert meta["collection_date_latest"] == "2026-12-22T00:00:00Z"
    assert meta["combined_quota"]["search_calls"] == 80
    assert meta["combined_quota"]["general_units"] == 10000
    assert meta["combined_quota"]["quota_caps"] == {"max_search_calls": 80, "max_units": 13000}
    assert meta["queries"] == ["q1", "q2", "q3"]
    assert meta["filter_drop_reasons"]["under_40_posts"] == 1
    assert meta["filter_drop_reasons"]["too_new"] == 2
    assert meta["filter_drop_reasons"]["hidden_subscribers"] == 1
    assert meta["deduplication"]["duplicate_creators_removed"] == 2
    assert meta["deduplication"]["duplicate_posts_removed"] == 5
    assert meta["deduplication"]["creators_failed_quality_gate"] == 1
    assert meta["deduplication"]["posts_removed_by_quality_gate"] == 39
