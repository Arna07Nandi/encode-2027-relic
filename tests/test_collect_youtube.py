import csv
import gzip
import http.client
import io
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DATA = REPO_ROOT / "src" / "data"
if str(SRC_DATA) not in sys.path:
    sys.path.insert(0, str(SRC_DATA))

import collect_youtube as cy  # noqa: E402


class FakeHTTPResponse:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode("utf-8")
        self.headers = {}

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_parse_env_file_and_env_var(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        'YOUTUBE_API_KEY="abc123"\n'
        "export OTHER='value'\n"
        "EMPTY=\n",
        encoding="utf-8",
    )
    parsed = cy.parse_env_file(env_file)
    assert parsed["YOUTUBE_API_KEY"] == "abc123"
    assert parsed["OTHER"] == "value"
    assert parsed["EMPTY"] == ""

    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    assert cy.load_api_key(env_file) == "abc123"

    monkeypatch.setenv("YOUTUBE_API_KEY", "env-key")
    assert cy.load_api_key(env_file) == "env-key"


def test_missing_api_key_error(tmp_path, monkeypatch):
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    with pytest.raises(cy.EnvError):
        cy.load_api_key(tmp_path / "missing.env")

    bad_env = tmp_path / "bad.env"
    bad_env.write_text("NOT_ENOUGH\n", encoding="utf-8")
    with pytest.raises(cy.EnvError):
        cy.parse_env_file(bad_env)


def test_quota_tracking_and_hard_caps(monkeypatch):
    calls = []

    def fake_urlopen(request, timeout=30):
        calls.append(request.full_url)
        return FakeHTTPResponse({"items": []})

    monkeypatch.setattr(cy, "urlopen", fake_urlopen)

    quota = cy.QuotaTracker(max_search_calls=1, max_units=2)
    client = cy.YouTubeClient("TEST_KEY", quota)
    client.search_channels("query one")
    with pytest.raises(cy.QuotaExceededError):
        client.search_channels("query two")
    assert quota.search_calls == 1
    assert len(calls) == 1

    unit_quota = cy.QuotaTracker(max_search_calls=5, max_units=1)
    unit_client = cy.YouTubeClient("TEST_KEY", unit_quota)
    unit_client.list_channels(["a"])
    with pytest.raises(cy.QuotaExceededError):
        unit_client.list_channels(["b"])
    assert unit_quota.general_units == 1
    assert len(calls) == 2


@pytest.mark.parametrize(
    "count,expected",
    [
        (0, "<10k"),
        (9999, "<10k"),
        (10000, "10k-49,999"),
        (49999, "10k-49,999"),
        (50000, "50k-249,999"),
        (249999, "50k-249,999"),
        (250000, "250k-999,999"),
        (999999, "250k-999,999"),
        (1000000, "1M+"),
        (5000000, "1M+"),
    ],
)
def test_subscriber_band_bucketing(count, expected):
    assert cy.subscriber_band(count) == expected


def make_posts(count, span_days):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    if count == 1:
        dates = [start]
    else:
        total_seconds = span_days * 86400
        dates = [start + timedelta(seconds=(total_seconds * i) / (count - 1)) for i in range(count)]
    return [{"published_at": iso(dt)} for dt in dates]


def test_quality_gate():
    assert cy.check_quality_gate(make_posts(40, 390)) == (True, "")
    assert cy.check_quality_gate(make_posts(40, 365)) == (True, "")
    assert cy.check_quality_gate(make_posts(39, 390)) == (False, "under_40_posts")
    assert cy.check_quality_gate(make_posts(40, 364)) == (False, "under_365_day_span")


def test_discovery_plan_queries_unique_and_ordered():
    plan = cy.build_discovery_plan(45)
    assert len(plan) == 45
    gaming = [spec for spec in plan if spec["domain"] == "gaming_tech"]
    lifestyle = [spec for spec in plan if spec["domain"] == "lifestyle"]
    assert len(gaming) == 29
    assert len(lifestyle) == 16
    assert len({spec["query"] for spec in plan}) == 45
    assert len({spec["query"] for spec in gaming}) == 29
    assert len({spec["query"] for spec in lifestyle}) == 16
    for spec in plan:
        expected_order = "date" if spec["band_hint"] in ("<10k", "10k-49,999") else "relevance"
        assert spec["order"] == expected_order


class PaginationStubClient:
    def __init__(self, pages):
        self.pages = pages
        self.calls = 0

    def list_playlist_items(self, playlist_id, page_token=None):
        page = self.pages[self.calls]
        self.calls += 1
        return page


def make_playlist_page(video_ids, published_dates, next_page_token=None):
    items = [
        {"contentDetails": {"videoId": vid, "videoPublishedAt": iso(dt)}}
        for vid, dt in zip(video_ids, published_dates)
    ]
    page = {"items": items}
    if next_page_token:
        page["nextPageToken"] = next_page_token
    return page


def test_early_pagination_stop():
    now = datetime(2026, 12, 23, tzinfo=timezone.utc)
    page1_ids = [f"p1_{i:02d}" for i in range(50)]
    page1_dates = [now - timedelta(days=i) for i in range(50)]
    page2_ids = [f"p2_{i:02d}" for i in range(50)]
    page2_dates = [now - timedelta(days=50 + i) for i in range(49)] + [now - timedelta(days=600)]
    page3_ids = [f"p3_{i:02d}" for i in range(50)]
    page3_dates = [now - timedelta(days=651 + i) for i in range(50)]
    client = PaginationStubClient(
        [
            make_playlist_page(page1_ids, page1_dates, "page2"),
            make_playlist_page(page2_ids, page2_dates, "page3"),
            make_playlist_page(page3_ids, page3_dates, "page4"),
        ]
    )
    ids = cy.fetch_upload_video_ids(client, "UU_test", now, max_pages=8)
    assert client.calls == 2
    assert len(ids) == 100
    assert ids[0] == "p1_00" and ids[-1] == "p2_49"

    # Do not stop on the first page when fewer than 50 videos are fetched.
    short_client = PaginationStubClient(
        [
            make_playlist_page(
                [f"s1_{i:02d}" for i in range(10)],
                [now - timedelta(days=600)] * 10,
                "page2",
            ),
            make_playlist_page(
                [f"s2_{i:02d}" for i in range(50)],
                [now - timedelta(days=i) for i in range(50)],
                "page3",
            ),
            make_playlist_page(
                [f"s3_{i:02d}" for i in range(50)],
                [now - timedelta(days=i) for i in range(50)],
                "page4",
            ),
        ]
    )
    short_ids = cy.fetch_upload_video_ids(short_client, "UU_test", now, max_pages=8)
    assert short_client.calls == 2
    assert len(short_ids) == 60


def build_fake_api(now):
    channel_items = {}
    videos = {}
    uploads = {}
    gaming_ids = []
    lifestyle_ids = []

    def add_channel(cid, domain, subs, created, video_count=100, hidden=False, add_posts=True):
        statistics = {"videoCount": str(video_count)}
        if hidden:
            statistics["hiddenSubscriberCount"] = True
            statistics["subscriberCount"] = str(subs)
        else:
            statistics["subscriberCount"] = str(subs)
        playlist_id = "UU" + cid
        channel_items[cid] = {
            "id": cid,
            "snippet": {"title": f"Title {cid}", "publishedAt": iso(created)},
            "statistics": statistics,
            "contentDetails": {"relatedPlaylists": {"uploads": playlist_id}},
        }
        if domain == "gaming_tech":
            gaming_ids.append(cid)
        else:
            lifestyle_ids.append(cid)

        playlist_items = []
        if add_posts:
            for i in range(40):
                vid = f"{cid}_v{i:02d}"
                published = now - timedelta(days=400 - i * 10)
                if i == 0:
                    description = "Line one\nLine two\r\n" + ("x" * 450)
                else:
                    description = f"Description {i}\nsecond line"
                videos[vid] = {
                    "id": vid,
                    "snippet": {
                        "channelId": cid,
                        "publishedAt": iso(published),
                        "title": f"Video {i}",
                        "description": description,
                        "tags": ["tagA", "tagB"] if i % 2 == 0 else [],
                        "categoryId": "20",
                    },
                    "statistics": {
                        "viewCount": str(1000 + i),
                        "likeCount": str(10 + i),
                        "commentCount": str(i % 5),
                    },
                    "contentDetails": {"duration": "PT5M30S"},
                }
                playlist_items.append(
                    {"contentDetails": {"videoId": vid, "videoPublishedAt": iso(published)}}
                )

            # Add invalid videos that must be skipped without breaking the quality gate.
            if cid == "G0a":
                bad_id = cid + "_bad_view"
                videos[bad_id] = {
                    "id": bad_id,
                    "snippet": {
                        "channelId": cid,
                        "publishedAt": iso(now - timedelta(days=100)),
                        "title": "Bad view",
                        "description": "",
                        "tags": [],
                        "categoryId": "20",
                    },
                    "statistics": {"likeCount": "1", "commentCount": "0"},
                    "contentDetails": {"duration": "PT1M"},
                }
                playlist_items.append(
                    {
                        "contentDetails": {
                            "videoId": bad_id,
                            "videoPublishedAt": iso(now - timedelta(days=100)),
                        }
                    }
                )
            if cid == "G0b":
                bad_id = cid + "_bad_published"
                videos[bad_id] = {
                    "id": bad_id,
                    "snippet": {
                        "channelId": cid,
                        "title": "Bad published",
                        "description": "",
                        "tags": [],
                        "categoryId": "20",
                    },
                    "statistics": {"viewCount": "5", "likeCount": "0", "commentCount": "0"},
                    "contentDetails": {"duration": "PT1M"},
                }
                playlist_items.append(
                    {
                        "contentDetails": {
                            "videoId": bad_id,
                            "videoPublishedAt": iso(now - timedelta(days=100)),
                        }
                    }
                )

        uploads[playlist_id] = playlist_items

    old = now - timedelta(days=800)
    # Gaming creators: 2 in band 0, 1 in each of bands 1-4.
    add_channel("G0a", "gaming_tech", 5000, old)
    add_channel("G0b", "gaming_tech", 9000, old)
    add_channel("G1", "gaming_tech", 20000, old)
    add_channel("G2", "gaming_tech", 100000, old)
    add_channel("G3", "gaming_tech", 500000, old)
    add_channel("G4", "gaming_tech", 2000000, old)
    # Filtered gaming channels.
    add_channel("G_hidden", "gaming_tech", 5000, old, hidden=True, add_posts=False)
    add_channel("G_lowvid", "gaming_tech", 5000, old, video_count=20, add_posts=False)
    add_channel("G_new", "gaming_tech", 5000, now - timedelta(days=100), add_posts=False)
    # Lifestyle creators: 1 in each of bands 0-3.
    add_channel("L0", "lifestyle", 8000, old)
    add_channel("L1", "lifestyle", 30000, old)
    add_channel("L2", "lifestyle", 120000, old)
    add_channel("L3", "lifestyle", 600000, old)

    return {
        "channels": channel_items,
        "videos": videos,
        "uploads": uploads,
        "gaming_ids": gaming_ids,
        "lifestyle_ids": lifestyle_ids,
    }


def test_outputs_and_quota_integrity(tmp_path, monkeypatch):
    now = cy.utc_now()
    api = build_fake_api(now)
    plan = cy.build_discovery_plan(5)
    gaming_query = plan[0]["query"]
    lifestyle_query = next(spec["query"] for spec in plan if spec["domain"] == "lifestyle")

    def fake_urlopen(request, timeout=30):
        parsed = urlparse(request.full_url)
        endpoint = parsed.path.rsplit("/", 1)[-1]
        qs = {key: values[0] for key, values in parse_qs(parsed.query).items()}
        assert qs.get("key") == "TEST_KEY"
        if endpoint == "search":
            assert qs.get("type") == "video"
            assert qs.get("relevanceLanguage") == "en"
            assert qs.get("publishedAfter")
            q = qs.get("q")
            if q == gaming_query:
                ids = api["gaming_ids"]
            elif q == lifestyle_query:
                ids = api["lifestyle_ids"]
            else:
                ids = []
            payload = {
                "items": [
                    {"id": {"videoId": f"vid_{cid}"}, "snippet": {"channelId": cid}}
                    for cid in ids
                ]
            }
        elif endpoint == "channels":
            ids = qs["id"].split(",")
            payload = {"items": [api["channels"][cid] for cid in ids if cid in api["channels"]]}
        elif endpoint == "playlistItems":
            payload = {"items": api["uploads"].get(qs["playlistId"], [])}
        elif endpoint == "videos":
            ids = qs["id"].split(",")
            payload = {"items": [api["videos"][vid] for vid in ids if vid in api["videos"]]}
        else:
            raise AssertionError(f"Unexpected endpoint: {endpoint}")
        return FakeHTTPResponse(payload)

    monkeypatch.setattr(cy, "urlopen", fake_urlopen)
    monkeypatch.setenv("YOUTUBE_API_KEY", "TEST_KEY")

    data_dir = tmp_path / "data"
    code = cy.main(
        [
            "--max-search-calls", "5",
            "--target-channels", "10",
            "--max-pages-per-channel", "1",
            "--max-units", "9000",
            "--data-dir", str(data_dir),
            "--env-file", str(tmp_path / "missing.env"),
        ]
    )
    assert code == 0

    # creators.csv
    with open(data_dir / "creators.csv", newline="", encoding="utf-8") as handle:
        creator_rows = list(csv.DictReader(handle))
    assert len(creator_rows) == 10
    assert {row["channel_id"] for row in creator_rows} == {
        "G0a", "G0b", "G1", "G2", "G3", "G4", "L0", "L1", "L2", "L3"
    }
    assert sum(1 for row in creator_rows if row["domain"] == "gaming_tech") == 6
    assert sum(1 for row in creator_rows if row["domain"] == "lifestyle") == 4

    # posts.csv.gz
    with gzip.open(data_dir / "posts.csv.gz", "rt", newline="", encoding="utf-8") as handle:
        post_rows = list(csv.DictReader(handle))
    assert len(post_rows) == 400
    assert list(post_rows[0].keys()) == cy.POST_FIELDS
    for row in post_rows:
        assert int(row["view_count"]) >= 0
        assert len(row["description"]) <= 400
        assert "\n" not in row["description"]
        assert "\r" not in row["description"]
    first_desc = next(row["description"] for row in post_rows if row["video_id"] == "G0a_v00")
    assert len(first_desc) == 400
    tags_row = next(row for row in post_rows if row["video_id"] == "G0a_v00")
    assert tags_row["tags"] == "tagA|tagB"

    # collection_meta.json
    with open(data_dir / "collection_meta.json", encoding="utf-8") as handle:
        meta = json.load(handle)
    assert meta["collection_date"].endswith("Z")
    assert len(meta["queries"]) == 5
    assert meta["search_calls"] == 5
    assert meta["general_units"] == 21
    assert meta["counts_by_domain"] == {"gaming_tech": 6, "lifestyle": 4}
    assert meta["counts_by_subscriber_band"] == {
        "<10k": 3,
        "10k-49,999": 2,
        "50k-249,999": 2,
        "250k-999,999": 2,
        "1M+": 1,
    }
    assert meta["filter_drop_reasons"]["hidden_subscribers"] == 1
    assert meta["filter_drop_reasons"]["too_few_videos"] == 1
    assert meta["filter_drop_reasons"]["too_new"] == 1
    assert meta["invalid_posts_skipped"] == 2
    assert meta["total_creators"] == 10
    assert meta["total_posts"] == 400

    # checkpoint integrity
    with open(data_dir / "checkpoint.json", encoding="utf-8") as handle:
        checkpoint = json.load(handle)
    assert checkpoint["stage"] == "completed"
    assert len(checkpoint["selected_channels"]) == 10
    assert len(checkpoint["processed_channel_ids"]) == 10


def make_fake_api_urlopen(api, plan, fail_endpoint=None, fail_reason="quotaExceeded"):
    gaming_query = plan[0]["query"]
    lifestyle_query = next(spec["query"] for spec in plan if spec["domain"] == "lifestyle")

    def fake_urlopen(request, timeout=30):
        parsed = urlparse(request.full_url)
        endpoint = parsed.path.rsplit("/", 1)[-1]
        qs = {key: values[0] for key, values in parse_qs(parsed.query).items()}
        if fail_endpoint == endpoint:
            body = json.dumps(
                {
                    "error": {
                        "code": 403,
                        "message": "The request cannot be completed because you have exceeded your quota.",
                        "errors": [
                            {"reason": fail_reason, "domain": "youtube.quota", "message": "quota"}
                        ],
                    }
                }
            ).encode("utf-8")
            raise cy.HTTPError(request.full_url, 403, "Forbidden", {}, io.BytesIO(body))
        if endpoint == "search":
            q = qs.get("q")
            if q == gaming_query:
                ids = api["gaming_ids"]
            elif q == lifestyle_query:
                ids = api["lifestyle_ids"]
            else:
                ids = []
            payload = {
                "items": [
                    {"id": {"videoId": f"vid_{cid}"}, "snippet": {"channelId": cid}}
                    for cid in ids
                ]
            }
        elif endpoint == "channels":
            ids = qs["id"].split(",")
            payload = {"items": [api["channels"][cid] for cid in ids if cid in api["channels"]]}
        elif endpoint == "playlistItems":
            payload = {"items": api["uploads"].get(qs["playlistId"], [])}
        elif endpoint == "videos":
            ids = qs["id"].split(",")
            payload = {"items": [api["videos"][vid] for vid in ids if vid in api["videos"]]}
        else:
            raise AssertionError(f"Unexpected endpoint: {endpoint}")
        return FakeHTTPResponse(payload)

    return fake_urlopen


def test_request_retries_after_remote_disconnected(monkeypatch):
    attempts = []
    sleeps = []

    def fake_urlopen(request, timeout=30):
        attempts.append(1)
        if len(attempts) < 3:
            raise http.client.RemoteDisconnected("Remote end closed connection without response")
        return FakeHTTPResponse({"items": []})

    monkeypatch.setattr(cy, "urlopen", fake_urlopen)
    monkeypatch.setattr(cy.time, "sleep", lambda seconds: sleeps.append(seconds))
    quota = cy.QuotaTracker(max_search_calls=5, max_units=5)
    client = cy.YouTubeClient("TEST_KEY", quota)
    assert client.search_channels("query") == []
    assert len(attempts) == 3
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] <= 1.25
    assert 2.0 <= sleeps[1] <= 2.25
    assert quota.search_calls == 1

    always_fail_attempts = []

    def always_fail(request, timeout=30):
        always_fail_attempts.append(1)
        raise http.client.RemoteDisconnected("closed")

    monkeypatch.setattr(cy, "urlopen", always_fail)
    sleeps.clear()
    with pytest.raises(cy.YouTubeAPIError):
        client.search_channels("query two")
    assert len(always_fail_attempts) == 4
    assert len(sleeps) == 3


def test_quota_exceeded_saves_checkpoint_and_exits_zero(tmp_path, monkeypatch, capsys):
    now = cy.utc_now()
    api = build_fake_api(now)
    plan = cy.build_discovery_plan(5)
    monkeypatch.setattr(cy, "urlopen", make_fake_api_urlopen(api, plan, fail_endpoint="playlistItems"))
    monkeypatch.setenv("YOUTUBE_API_KEY", "TEST_KEY")

    data_dir = tmp_path / "batch"
    code = cy.main(
        [
            "--max-search-calls", "5",
            "--target-channels", "10",
            "--max-pages-per-channel", "1",
            "--max-units", "9000",
            "--output-dir", str(data_dir),
            "--env-file", str(tmp_path / "missing.env"),
        ]
    )
    assert code == 0
    checkpoint_path = data_dir / "checkpoint.json"
    assert checkpoint_path.exists()
    with open(checkpoint_path, encoding="utf-8") as handle:
        checkpoint = json.load(handle)
    assert checkpoint["stage"] == "quota_exceeded"
    assert len(checkpoint["selected_channels"]) == 10
    assert checkpoint["processed_channel_ids"] == []
    assert not (data_dir / "creators.csv").exists()
    output = capsys.readouterr()
    combined = output.out + output.err
    assert "quota" in combined.lower()
    assert str(checkpoint_path) in combined
    assert "--resume" in combined


def test_batch1_and_batch2_query_presets_have_zero_overlap():
    batch1 = cy.build_discovery_plan(45, preset="batch1")
    batch2 = cy.build_discovery_plan(35, preset="batch2")
    assert len(batch1) == 45
    assert len(batch2) == 35
    queries1 = [spec["query"] for spec in batch1]
    queries2 = [spec["query"] for spec in batch2]
    assert len(set(queries1)) == 45
    assert len(set(queries2)) == 35
    assert set(queries1).isdisjoint(queries2)

    gaming2 = [spec for spec in batch2 if spec["domain"] == "gaming_tech"]
    lifestyle2 = [spec for spec in batch2 if spec["domain"] == "lifestyle"]
    assert len(gaming2) == 23
    assert len(lifestyle2) == 12
    assert sum(1 for spec in batch2 if spec["band_hint"] == "50k-249,999") == 11
    for spec in batch2:
        expected_order = "date" if spec["band_hint"] in ("<10k", "10k-49,999") else "relevance"
        assert spec["order"] == expected_order
    with pytest.raises(ValueError):
        cy.build_discovery_plan(36, preset="batch2")

    parser = cy.build_parser()
    batch2_defaults = cy.resolve_args(parser.parse_args(["--query-preset", "batch2"]))
    assert batch2_defaults.max_search_calls == 35
    assert batch2_defaults.max_units == 4000
    batch1_defaults = cy.resolve_args(parser.parse_args([]))
    assert batch1_defaults.max_search_calls == 45
    assert batch1_defaults.max_units == 9000
    assert batch1_defaults.output_dir == "data"


def test_exclude_creators_csv_skips_existing_channel_ids(tmp_path, monkeypatch):
    now = cy.utc_now()
    api = build_fake_api(now)
    plan = cy.build_discovery_plan(5)
    monkeypatch.setattr(cy, "urlopen", make_fake_api_urlopen(api, plan))
    monkeypatch.setenv("YOUTUBE_API_KEY", "TEST_KEY")

    exclude_path = tmp_path / "existing_creators.csv"
    exclude_path.write_text(
        "channel_id,title\nG0a,Existing gaming\nL3,Existing lifestyle\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "data_batch2"
    code = cy.main(
        [
            "--max-search-calls", "5",
            "--target-channels", "10",
            "--max-pages-per-channel", "1",
            "--max-units", "9000",
            "--exclude-creators-csv", str(exclude_path),
            "--output-dir", str(data_dir),
            "--env-file", str(tmp_path / "missing.env"),
        ]
    )
    assert code == 0
    with open(data_dir / "creators.csv", newline="", encoding="utf-8") as handle:
        creator_rows = list(csv.DictReader(handle))
    channel_ids = {row["channel_id"] for row in creator_rows}
    assert "G0a" not in channel_ids
    assert "L3" not in channel_ids
    assert channel_ids == {"G0b", "G1", "G2", "G3", "G4", "L0", "L1", "L2"}
    with open(data_dir / "collection_meta.json", encoding="utf-8") as handle:
        meta = json.load(handle)
    assert meta["filter_drop_reasons"]["excluded_existing_creator"] == 2
    with open(data_dir / "checkpoint.json", encoding="utf-8") as handle:
        checkpoint = json.load(handle)
    selected_ids = {row["channel_id"] for row in checkpoint["selected_channels"]}
    assert "G0a" not in selected_ids
    assert "L3" not in selected_ids
