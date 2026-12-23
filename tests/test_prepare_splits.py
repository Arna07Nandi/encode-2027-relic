import csv
import gzip
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DATA = REPO_ROOT / "src" / "data"
if str(SRC_DATA) not in sys.path:
    sys.path.insert(0, str(SRC_DATA))

import prepare_splits as ps  # noqa: E402

CREATOR_FIELDS = [
    "channel_id",
    "title",
    "domain",
    "subscriber_count",
    "subscriber_band",
    "video_count",
    "channel_created_at",
    "uploads_playlist_id",
    "valid_posts",
    "first_post_at",
    "last_post_at",
]
POST_FIELDS = [
    "video_id",
    "channel_id",
    "published_at",
    "title",
    "description",
    "tags",
    "category_id",
    "duration",
    "view_count",
    "like_count",
    "comment_count",
]


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_anchor_and_split_date_math():
    collection = datetime(2026, 12, 23, 10, 0, 0, tzinfo=timezone.utc)
    bounds = ps.compute_boundaries(collection)
    anchor = datetime(2026, 11, 23, 10, 0, 0, tzinfo=timezone.utc)
    test_start = datetime(2026, 9, 28, 10, 0, 0, tzinfo=timezone.utc)
    tuning_start = datetime(2026, 8, 3, 10, 0, 0, tzinfo=timezone.utc)

    assert bounds["anchor"] == anchor
    assert bounds["anchor"] == collection - timedelta(days=30)
    assert bounds["final_test_start"] == test_start
    assert bounds["final_test_start"] == anchor - timedelta(days=56)
    assert bounds["final_test_end"] == anchor
    assert bounds["tuning_start"] == tuning_start
    assert bounds["tuning_start"] == anchor - timedelta(days=112)
    assert bounds["tuning_end"] == test_start
    assert bounds["train_end"] == tuning_start
    assert (bounds["final_test_end"] - bounds["final_test_start"]) == timedelta(days=56)
    assert (bounds["tuning_end"] - bounds["tuning_start"]) == timedelta(days=56)

    assert ps.classify_post(test_start, bounds) == ps.SPLIT_FINAL_TEST
    assert ps.classify_post(test_start - timedelta(seconds=1), bounds) == ps.SPLIT_TUNING
    assert ps.classify_post(anchor, bounds) == ps.SPLIT_FINAL_TEST
    assert ps.classify_post(anchor + timedelta(seconds=1), bounds) == ps.SPLIT_EXCLUDED
    assert ps.classify_post(tuning_start, bounds) == ps.SPLIT_TUNING
    assert ps.classify_post(tuning_start - timedelta(seconds=1), bounds) == ps.SPLIT_TRAIN

    merged_dt, merged_source = ps.resolve_collection_date(
        {
            "collection_date": "2026-12-20T00:00:00Z",
            "collection_date_latest": "2026-12-23T00:00:00Z",
        }
    )
    assert merged_source == "collection_date_latest"
    assert merged_dt == datetime(2026, 12, 23, tzinfo=timezone.utc)

    single_dt, single_source = ps.resolve_collection_date(
        {"collection_date": "2026-12-21T00:00:00Z"}
    )
    assert single_source == "collection_date"
    assert single_dt == datetime(2026, 12, 21, tzinfo=timezone.utc)

    with pytest.raises(ps.SplitError):
        ps.resolve_collection_date({})


def test_plan_dates_exact_five_weekly():
    bounds = ps.compute_boundaries(datetime(2026, 12, 23, tzinfo=timezone.utc))
    plan_dates = ps.build_plan_dates(bounds["final_test_start"])
    expected = [
        datetime(2026, 9, 28, tzinfo=timezone.utc) + timedelta(days=7 * i)
        for i in range(5)
    ]
    assert plan_dates == expected
    assert len(plan_dates) == 5
    assert plan_dates[0] == bounds["final_test_start"]
    assert plan_dates[-1] + timedelta(days=28) == bounds["final_test_end"]
    for earlier, later in zip(plan_dates, plan_dates[1:]):
        assert later - earlier == timedelta(days=7)


def test_unseen_creator_holdout_deterministic_and_disjoint():
    creator_ids = [f"C{i:02d}" for i in range(20)]
    unseen, seen = ps.select_unseen_creators(creator_ids, seed=42, unseen_ratio=0.10)
    unseen_again, seen_again = ps.select_unseen_creators(
        list(reversed(creator_ids)), seed=42, unseen_ratio=0.10
    )
    assert (unseen, seen) == (unseen_again, seen_again)
    assert len(unseen) == 2
    assert unseen == sorted(unseen)
    assert set(unseen).isdisjoint(seen)
    assert sorted(unseen + seen) == sorted(creator_ids)
    expected = sorted(random.Random(42).sample(sorted(creator_ids), 2))
    assert unseen == expected
    other_unseen, _ = ps.select_unseen_creators(creator_ids, seed=7, unseen_ratio=0.10)
    assert other_unseen != unseen


def test_compute_usual_result_enforces_lag_and_window():
    prediction = datetime(2026, 10, 10, 12, 0, 0, tzinfo=timezone.utc)
    cutoff = prediction - timedelta(days=7)

    allowed_dates = [cutoff - timedelta(days=offset) for offset in range(10)]
    allowed_views = [10 - offset for offset in range(10)]
    assert ps.compute_usual_result(allowed_dates, allowed_views, prediction) == 5.5
    assert ps.compute_usual_result(
        list(reversed(allowed_dates)), list(reversed(allowed_views)), prediction
    ) == 5.5

    # Posts 1-6 days before prediction and future posts are rejected.
    disallowed_dates = [
        prediction - timedelta(days=6),
        prediction - timedelta(days=1),
        prediction,
        prediction + timedelta(days=1),
    ]
    dates = allowed_dates + disallowed_dates
    views = allowed_views + [9999, 9999, 9999, 9999]
    assert ps.compute_usual_result(dates, views, prediction) == 5.5

    # 9 allowed posts plus recent/future high-view posts still return None.
    recent_and_future = [
        prediction - timedelta(days=6),
        prediction - timedelta(days=1),
        prediction + timedelta(days=1),
    ]
    assert ps.compute_usual_result(
        allowed_dates[:9] + recent_and_future,
        allowed_views[:9] + [9999, 9999, 9999],
        prediction,
    ) is None

    # The exact cutoff timestamp is allowed; one second after it is not.
    at_cutoff = [cutoff - timedelta(days=offset) for offset in range(9)] + [cutoff]
    after_cutoff = [cutoff - timedelta(days=offset) for offset in range(9)] + [
        cutoff + timedelta(seconds=1)
    ]
    assert ps.compute_usual_result(at_cutoff, [7] * 10, prediction) == 7
    assert ps.compute_usual_result(after_cutoff, [7] * 10, prediction) is None

    # lag_days=0 still requires strictly earlier than prediction_date.
    just_before = [prediction - timedelta(seconds=1) - timedelta(days=i) for i in range(10)]
    exactly_at = [prediction - timedelta(days=i) for i in range(10)]
    assert ps.compute_usual_result(just_before, [7] * 10, prediction, lag_days=0) == 7
    assert ps.compute_usual_result(exactly_at, [7] * 10, prediction, lag_days=0) is None

    # Only the latest `window` allowed posts are used, and odd windows work.
    older_to_newer_dates = [
        cutoff - timedelta(days=14) + timedelta(days=i) for i in range(15)
    ]
    older_to_newer_views = [i + 1 for i in range(15)]
    assert ps.compute_usual_result(
        older_to_newer_dates, older_to_newer_views, prediction
    ) == 10.5
    assert ps.compute_usual_result(
        older_to_newer_dates, older_to_newer_views, prediction, window=11
    ) == 10


def write_fixture(data_dir, single_batch=False):
    data_dir.mkdir(parents=True, exist_ok=True)
    bands = ["<10k", "10k-49,999", "50k-249,999", "250k-999,999", "1M+"]
    creators = []
    for index in range(10):
        channel_id = f"C{index:02d}"
        creators.append(
            {
                "channel_id": channel_id,
                "title": f"Title {channel_id}",
                "domain": "gaming_tech" if index < 6 else "lifestyle",
                "subscriber_count": str(5_000 * (index + 1)),
                "subscriber_band": bands[index % 5],
                "video_count": "102",
                "channel_created_at": "2024-01-01T00:00:00Z",
                "uploads_playlist_id": "UU" + channel_id,
                "valid_posts": "102",
                "first_post_at": "2025-01-01T00:00:00Z",
                "last_post_at": "2026-12-09T00:00:00Z",
            }
        )
    with open(data_dir / "creators.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CREATOR_FIELDS)
        writer.writeheader()
        for row in creators:
            writer.writerow(row)

    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    posts = []
    for c_index, creator in enumerate(creators):
        channel_id = creator["channel_id"]
        for i in range(102):
            published = start + timedelta(days=7 * i)
            posts.append(
                {
                    "video_id": f"{channel_id}_v{i:03d}",
                    "channel_id": channel_id,
                    "published_at": iso(published),
                    "title": f"Café review {i}" if i % 11 == 0 else f"Video {channel_id} {i}",
                    "description": "",
                    "tags": "",
                    "category_id": "20",
                    "duration": "PT45S" if i % 5 == 0 else "PT10M",
                    "view_count": str(100 + i * 3 + c_index),
                    "like_count": "10",
                    "comment_count": "1",
                }
            )
    with gzip.open(data_dir / "posts.csv.gz", "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=POST_FIELDS)
        writer.writeheader()
        for row in posts:
            writer.writerow(row)

    if single_batch:
        meta = {"collection_date": "2026-12-23T00:00:00Z"}
    else:
        meta = {
            "collection_date": "2026-12-20T00:00:00Z",
            "collection_date_earliest": "2026-12-20T00:00:00Z",
            "collection_date_latest": "2026-12-23T00:00:00Z",
            "batches": [
                {"input_dir": "data/batch1"},
                {"input_dir": "data/batch2"},
            ],
        }
    with open(data_dir / "collection_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
    return creators, posts


def test_end_to_end_splits_and_data_note(tmp_path):
    data_dir = tmp_path / "data"
    creators, posts = write_fixture(data_dir)
    splits_path = data_dir / "splits.json"
    note_path = tmp_path / "docs" / "DATA_NOTE.md"

    code = ps.main(
        [
            "--data-dir", str(data_dir),
            "--output-splits", str(splits_path),
            "--output-note", str(note_path),
            "--seed", "42",
            "--unseen-ratio", "0.10",
        ]
    )
    assert code == 0
    assert splits_path.exists()
    assert note_path.exists()

    with open(splits_path, encoding="utf-8") as handle:
        payload = json.load(handle)

    assert payload["seed"] == 42
    assert payload["unseen_ratio"] == 0.10
    assert payload["collection_date_source"] == "collection_date_latest"
    assert payload["anchor_utc"] == "2026-11-23T00:00:00Z"
    assert payload["split_timestamps"] == {
        "train_end_utc": "2026-08-03T00:00:00Z",
        "tuning_start_utc": "2026-08-03T00:00:00Z",
        "tuning_end_utc": "2026-09-28T00:00:00Z",
        "final_test_start_utc": "2026-09-28T00:00:00Z",
        "final_test_end_utc": "2026-11-23T00:00:00Z",
    }
    assert payload["plan_dates"] == [
        "2026-09-28T00:00:00Z",
        "2026-10-05T00:00:00Z",
        "2026-10-12T00:00:00Z",
        "2026-10-19T00:00:00Z",
        "2026-10-26T00:00:00Z",
    ]

    expected_unseen = sorted(
        random.Random(42).sample(sorted(row["channel_id"] for row in creators), 1)
    )
    assert payload["unseen_creator_ids"] == expected_unseen
    assert payload["unseen_creator_count"] == 1
    assert payload["seen_creator_count"] == 9
    assert payload["total_creators"] == 10
    assert payload["total_posts"] == len(posts) == 1020
    assert payload["counts_by_domain"] == {"gaming_tech": 6, "lifestyle": 4}
    band_counts = payload["counts_by_subscriber_band"]
    assert set(band_counts) == {
        "<10k",
        "10k-49,999",
        "50k-249,999",
        "250k-999,999",
        "1M+",
    }
    assert sum(band_counts.values()) == 10

    assert payload["split_post_counts"] == {
        "train": 830,
        "tuning": 80,
        "final_test": 80,
        "excluded_post_anchor": 30,
    }
    assert sum(payload["split_post_counts"].values()) == payload["total_posts"]
    stats = payload["split_stats"]
    assert stats["train"]["shorts"] == 170
    assert stats["tuning"]["shorts"] == 20
    assert stats["final_test"]["shorts"] == 10
    assert stats["excluded_post_anchor"]["shorts"] == 10
    assert stats["train"]["non_ascii_titles"] == 80
    assert stats["tuning"]["non_ascii_titles"] == 10
    assert stats["final_test"]["non_ascii_titles"] == 0
    assert stats["excluded_post_anchor"]["non_ascii_titles"] == 10
    for split_name in ("train", "tuning", "final_test", "excluded_post_anchor"):
        row = stats[split_name]
        assert 0.0 <= row["shorts_share"] <= 1.0
        assert 0.0 <= row["non_ascii_title_share"] <= 1.0
        assert row["posts"] == payload["split_post_counts"][split_name]

    assert payload["leakage_violations"] == 0
    assert len(payload["eligibility_by_plan_date"]) == 5
    for row in payload["eligibility_by_plan_date"]:
        assert row["eligible_creators"] == 10
        assert row["eligible_seen_creators"] == 9
        assert row["eligible_unseen_creators"] == 1

    note = note_path.read_text(encoding="utf-8")
    assert '# Data Note - EnCode 2027 ("Spend It Right")' in note
    for needle in (
        "YouTube Data API v3",
        "Terms of Service",
        "Single-snapshot cumulative views",
        "30-day anchor and 7-day lag rule",
        "Shorts mix",
        "Survivor and active-channel bias",
        "Random seed: 42",
        payload["anchor_utc"],
        expected_unseen[0],
        "2026-09-28T00:00:00Z",
        "2026-10-26T00:00:00Z",
        "Leakage violations: 0",
    ):
        assert needle in note

    # The same inputs must produce byte-identical outputs on a second run.
    splits_path_2 = data_dir / "splits_2.json"
    note_path_2 = tmp_path / "docs" / "DATA_NOTE_2.md"
    code_2 = ps.main(
        [
            "--data-dir", str(data_dir),
            "--output-splits", str(splits_path_2),
            "--output-note", str(note_path_2),
            "--seed", "42",
            "--unseen-ratio", "0.10",
        ]
    )
    assert code_2 == 0
    assert splits_path.read_bytes() == splits_path_2.read_bytes()
    assert note_path.read_bytes() == note_path_2.read_bytes()


def test_end_to_end_single_batch_metadata(tmp_path):
    data_dir = tmp_path / "single"
    write_fixture(data_dir, single_batch=True)
    splits_path = tmp_path / "splits.json"
    note_path = tmp_path / "DATA_NOTE.md"
    code = ps.main(
        [
            "--data-dir", str(data_dir),
            "--output-splits", str(splits_path),
            "--output-note", str(note_path),
            "--seed", "42",
            "--unseen-ratio", "0.10",
        ]
    )
    assert code == 0
    with open(splits_path, encoding="utf-8") as handle:
        payload = json.load(handle)
    assert payload["collection_date_source"] == "collection_date"
    assert payload["anchor_utc"] == "2026-11-23T00:00:00Z"
    assert payload["batch_count"] == 1
    assert payload["leakage_violations"] == 0
