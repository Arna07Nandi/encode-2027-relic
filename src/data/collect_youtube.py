#!/usr/bin/env python3
"""YouTube creator/post collector for the EnCode 2027 ("Spend It Right") project.

Standard library only. Runs on Windows Python 3.10+ and Linux Python 3.12+.
"""

import argparse
import csv
import gzip
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API_BASE = "https://www.googleapis.com/youtube/v3/"
DEFAULT_MAX_SEARCH_CALLS = 45
DEFAULT_MAX_UNITS = 9000
DEFAULT_TARGET_CHANNELS = 400
DEFAULT_MAX_PAGES_PER_CHANNEL = 8
CHECKPOINT_EVERY = 25
PAGE_SIZE = 50
MIN_TOTAL_VIDEOS = 50
MIN_CHANNEL_AGE_DAYS = 456  # about 15 months
DISCOVERY_LOOKBACK_DAYS = 60
PAGINATION_SPAN_DAYS = 548  # about 18 months
MIN_VIDEOS_BEFORE_EARLY_STOP = 50
QUALITY_MIN_POSTS = 40
QUALITY_MIN_SPAN_DAYS = 365

BAND_ORDER = ["<10k", "10k-49,999", "50k-249,999", "250k-999,999", "1M+"]
DOMAIN_GAMING = "gaming_tech"
DOMAIN_LIFESTYLE = "lifestyle"
DOMAIN_SPLIT = {DOMAIN_GAMING: 0.65, DOMAIN_LIFESTYLE: 0.35}

QUERY_BANK = {
    DOMAIN_GAMING: {
        "<10k": [
            "indie gaming channel",
            "budget gaming setup",
            "small gaming channel",
            "new gaming channel",
            "gaming on a budget",
            "hidden gem indie games",
        ],
        "10k-49,999": [
            "gaming headset review",
            "budget pc build",
            "gaming accessories review",
            "affordable gaming pc",
            "cheap gaming setup",
            "gaming chair review",
        ],
        "50k-249,999": [
            "pc hardware review",
            "mobile gaming tips",
            "mechanical keyboard review",
            "gaming laptop review",
            "best budget monitor",
            "handheld gaming review",
        ],
        "250k-999,999": [
            "tech review",
            "gaming monitor review",
            "gpu review",
            "pc build guide",
            "gaming mouse review",
            "console gaming review",
        ],
        "1M+": [
            "gaming setup",
            "pc hardware",
            "gaming",
            "gaming pc build",
            "gaming keyboard",
            "gaming review",
        ],
    },
    DOMAIN_LIFESTYLE: {
        "<10k": [
            "home workout beginner",
            "budget skincare routine",
            "beginner home workout",
            "skincare routine for beginners",
        ],
        "10k-49,999": [
            "home workout",
            "high protein recipes",
            "fitness routine for beginners",
            "healthy recipes for beginners",
        ],
        "50k-249,999": [
            "fitness routine",
            "skincare review",
            "home workout plan",
            "high protein meal ideas",
        ],
        "250k-999,999": [
            "healthy meal prep",
            "home fitness",
            "daily fitness routine",
            "skincare tips",
        ],
        "1M+": [
            "workout routine",
            "skincare routine",
            "healthy lifestyle tips",
            "full body workout",
        ],
    },
}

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


class EnvError(RuntimeError):
    """Raised when configuration or credentials are missing/invalid."""


class QuotaExceededError(RuntimeError):
    """Raised before a request when a configured quota cap would be exceeded."""


class YouTubeAPIError(RuntimeError):
    """Raised when a YouTube API request fails. Never includes the API key."""


class QuotaTracker:
    """Tracks search calls and general API units separately with hard caps."""

    def __init__(self, max_search_calls=DEFAULT_MAX_SEARCH_CALLS, max_units=DEFAULT_MAX_UNITS):
        self.max_search_calls = int(max_search_calls)
        self.max_units = int(max_units)
        self.search_calls = 0
        self.general_units = 0

    def consume_search(self, count=1):
        if self.search_calls + count > self.max_search_calls:
            raise QuotaExceededError(
                f"search_calls hard cap reached: used={self.search_calls}, "
                f"requested={count}, cap={self.max_search_calls}"
            )
        self.search_calls += count

    def consume_units(self, count=1):
        if self.general_units + count > self.max_units:
            raise QuotaExceededError(
                f"general_units hard cap reached: used={self.general_units}, "
                f"requested={count}, cap={self.max_units}"
            )
        self.general_units += count

    def to_dict(self):
        return {
            "max_search_calls": self.max_search_calls,
            "max_units": self.max_units,
            "search_calls": self.search_calls,
            "general_units": self.general_units,
        }

    @classmethod
    def from_dict(cls, data, max_search_calls=None, max_units=None):
        tracker = cls(
            max_search_calls if max_search_calls is not None else data.get("max_search_calls", DEFAULT_MAX_SEARCH_CALLS),
            max_units if max_units is not None else data.get("max_units", DEFAULT_MAX_UNITS),
        )
        tracker.search_calls = int(data.get("search_calls", 0))
        tracker.general_units = int(data.get("general_units", 0))
        return tracker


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


def parse_env_file(path):
    """Parse a minimal .env file without external dependencies."""
    result = {}
    env_path = Path(path)
    if not env_path.exists():
        return result
    for lineno, raw in enumerate(env_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            raise EnvError(f"Invalid .env line {lineno}: missing '='")
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise EnvError(f"Invalid .env line {lineno}: empty key")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        result[key] = value
    return result


def load_api_key(env_path=".env"):
    key = (os.environ.get("YOUTUBE_API_KEY") or "").strip()
    if not key:
        env = parse_env_file(env_path)
        key = (env.get("YOUTUBE_API_KEY") or "").strip()
    if not key:
        raise EnvError("YOUTUBE_API_KEY is missing. Set it in the environment or in a local .env file.")
    return key


def subscriber_band(count):
    if count < 10_000:
        return "<10k"
    if count < 50_000:
        return "10k-49,999"
    if count < 250_000:
        return "50k-249,999"
    if count < 1_000_000:
        return "250k-999,999"
    return "1M+"


def search_order_for_band(band):
    return "date" if band in ("<10k", "10k-49,999") else "relevance"


def build_discovery_plan(max_search_calls=DEFAULT_MAX_SEARCH_CALLS):
    """Build a deterministic, strictly unique query plan with ~65/35 split and all 5 bands."""
    if max_search_calls <= 0:
        return []
    gaming_target = int(round(max_search_calls * DOMAIN_SPLIT[DOMAIN_GAMING]))
    lifestyle_target = max_search_calls - gaming_target
    plan = []
    seen_queries = set()
    for domain, count in ((DOMAIN_GAMING, gaming_target), (DOMAIN_LIFESTYLE, lifestyle_target)):
        bank = QUERY_BANK[domain]
        per_band_cursor = {band: 0 for band in BAND_ORDER}
        for i in range(count):
            band = BAND_ORDER[i % len(BAND_ORDER)]
            cursor = per_band_cursor[band]
            options = bank[band]
            if cursor >= len(options):
                raise ValueError(
                    f"Not enough unique queries for domain={domain} band={band}; "
                    f"reduce --max-search-calls"
                )
            query = options[cursor]
            per_band_cursor[band] = cursor + 1
            if query in seen_queries:
                raise ValueError(f"Duplicate discovery query generated: {query}")
            seen_queries.add(query)
            plan.append(
                {
                    "domain": domain,
                    "band_hint": band,
                    "query": query,
                    "order": search_order_for_band(band),
                }
            )
    return plan


def chunked(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _to_int(value):
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


class YouTubeClient:
    def __init__(self, api_key, quota, timeout=30):
        if not api_key:
            raise EnvError("YouTube API key is empty")
        self.api_key = api_key
        self.quota = quota
        self.timeout = timeout

    def _request(self, endpoint, params, is_search=False):
        if is_search:
            self.quota.consume_search()
        else:
            self.quota.consume_units()
        query_items = list(params.items())
        query_items.append(("key", self.api_key))
        url = API_BASE + endpoint + "?" + urlencode(query_items)
        request = Request(url, headers={"Accept": "application/json"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
                headers = getattr(response, "headers", {}) or {}
                if headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
        except HTTPError as exc:
            # Never include the request URL because it contains the API key.
            raise YouTubeAPIError(f"YouTube API {endpoint} failed with HTTP {exc.code}") from None
        except URLError as exc:
            reason = getattr(exc, "reason", "network error")
            raise YouTubeAPIError(f"YouTube API {endpoint} network error: {reason}") from None
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise YouTubeAPIError(f"YouTube API {endpoint} returned invalid JSON") from None

    def search_channels(self, query, order="relevance", published_after=None, max_results=PAGE_SIZE):
        params = {
            "part": "snippet",
            "q": query,
            "type": "video",
            "relevanceLanguage": "en",
            "maxResults": max_results,
            "order": order,
        }
        if published_after:
            params["publishedAfter"] = published_after
        data = self._request("search", params, is_search=True)
        channel_ids = []
        for item in data.get("items", []):
            snippet = item.get("snippet") or {}
            channel_id = (item.get("id") or {}).get("channelId") or snippet.get("channelId")
            if channel_id:
                channel_ids.append(channel_id)
        return channel_ids

    def list_channels(self, channel_ids):
        data = self._request(
            "channels",
            {
                "part": "snippet,statistics,contentDetails",
                "id": ",".join(channel_ids),
                "maxResults": len(channel_ids),
            },
        )
        return data.get("items", [])

    def list_playlist_items(self, playlist_id, page_token=None):
        params = {
            "part": "contentDetails",
            "playlistId": playlist_id,
            "maxResults": PAGE_SIZE,
        }
        if page_token:
            params["pageToken"] = page_token
        return self._request("playlistItems", params)

    def list_videos(self, video_ids):
        data = self._request(
            "videos",
            {
                "part": "snippet,statistics,contentDetails",
                "id": ",".join(video_ids),
                "maxResults": len(video_ids),
            },
        )
        return data.get("items", [])


def fetch_channel_items(client, candidate_ids):
    items = []
    returned_ids = set()
    for batch in chunked(candidate_ids, PAGE_SIZE):
        for item in client.list_channels(batch):
            items.append(item)
            if item.get("id"):
                returned_ids.add(item["id"])
    missing_ids = [cid for cid in candidate_ids if cid not in returned_ids]
    return items, missing_ids


def filter_channels(items, collection_date_dt, domain_by_channel, drop_reasons):
    filtered = []
    for item in items:
        channel_id = item.get("id") or ""
        if not channel_id:
            continue
        snippet = item.get("snippet") or {}
        statistics = item.get("statistics") or {}
        content_details = item.get("contentDetails") or {}

        hidden = str(statistics.get("hiddenSubscriberCount", "false")).lower() == "true"
        subscriber_count = _to_int(statistics.get("subscriberCount"))
        if hidden or subscriber_count is None:
            drop_reasons["hidden_subscribers"] += 1
            continue

        video_count = _to_int(statistics.get("videoCount"))
        if video_count is None:
            video_count = 0
        if video_count < MIN_TOTAL_VIDEOS:
            drop_reasons["too_few_videos"] += 1
            continue

        created_at = parse_dt(snippet.get("publishedAt"))
        if created_at is None:
            drop_reasons["missing_channel_published_at"] += 1
            continue
        if collection_date_dt - created_at < timedelta(days=MIN_CHANNEL_AGE_DAYS):
            drop_reasons["too_new"] += 1
            continue

        uploads_playlist_id = ((content_details.get("relatedPlaylists") or {}).get("uploads") or "").strip()
        if not uploads_playlist_id:
            drop_reasons["missing_uploads_playlist"] += 1
            continue

        filtered.append(
            {
                "channel_id": channel_id,
                "title": snippet.get("title") or "",
                "domain": domain_by_channel.get(channel_id, "unknown"),
                "subscriber_count": subscriber_count,
                "subscriber_band": subscriber_band(subscriber_count),
                "video_count": video_count,
                "channel_created_at": format_utc(created_at),
                "uploads_playlist_id": uploads_playlist_id,
            }
        )
    return filtered


def select_balanced_channels(candidates, target_channels):
    """Select up to target_channels balanced across 5 bands and the 65/35 domain split."""
    if target_channels <= 0:
        return []
    gaming_total = int(round(target_channels * DOMAIN_SPLIT[DOMAIN_GAMING]))
    domain_totals = {
        DOMAIN_GAMING: gaming_total,
        DOMAIN_LIFESTYLE: target_channels - gaming_total,
    }
    quotas = {}
    for domain, total in domain_totals.items():
        base = total // len(BAND_ORDER)
        remainder = total % len(BAND_ORDER)
        for index, band in enumerate(BAND_ORDER):
            quotas[(band, domain)] = base + (1 if index < remainder else 0)

    buckets = {key: [] for key in quotas}
    for candidate in candidates:
        key = (candidate.get("subscriber_band"), candidate.get("domain"))
        if key in buckets:
            buckets[key].append(candidate)

    selected = []
    seen = set()
    for key in sorted(quotas.keys(), key=lambda k: (BAND_ORDER.index(k[0]), k[1])):
        for candidate in buckets[key][:quotas[key]]:
            cid = candidate["channel_id"]
            if cid not in seen:
                selected.append(candidate)
                seen.add(cid)

    if len(selected) < target_channels:
        for key in sorted(buckets.keys(), key=lambda k: (BAND_ORDER.index(k[0]), k[1])):
            for candidate in buckets[key]:
                if len(selected) >= target_channels:
                    break
                cid = candidate["channel_id"]
                if cid not in seen:
                    selected.append(candidate)
                    seen.add(cid)
            if len(selected) >= target_channels:
                break
    return selected[:target_channels]


def fetch_upload_video_ids(client, uploads_playlist_id, collection_date_dt, max_pages):
    video_ids = []
    page_token = None
    oldest_fetched = None
    for _ in range(max_pages):
        data = client.list_playlist_items(uploads_playlist_id, page_token)
        items = data.get("items", [])
        if not items:
            break
        for item in items:
            details = item.get("contentDetails") or {}
            video_id = details.get("videoId")
            published_raw = details.get("videoPublishedAt")
            if published_raw:
                published_dt = parse_dt(published_raw)
                if published_dt is not None and (oldest_fetched is None or published_dt < oldest_fetched):
                    oldest_fetched = published_dt
            if video_id:
                video_ids.append(video_id)
        unique_count = len(set(video_ids))
        if (
            unique_count >= MIN_VIDEOS_BEFORE_EARLY_STOP
            and oldest_fetched is not None
            and (collection_date_dt - oldest_fetched) > timedelta(days=PAGINATION_SPAN_DAYS)
        ):
            break
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    # Preserve order while removing duplicates.
    return list(dict.fromkeys(video_ids))


def normalize_post(item, fallback_channel_id):
    video_id = item.get("id")
    snippet = item.get("snippet") or {}
    statistics = item.get("statistics") or {}
    content_details = item.get("contentDetails") or {}
    published_at = snippet.get("publishedAt")
    if not video_id or not published_at:
        return None
    if "viewCount" not in statistics:
        return None
    view_count = _to_int(statistics.get("viewCount"))
    if view_count is None:
        return None
    if parse_dt(published_at) is None:
        return None

    description = str(snippet.get("description") or "")
    description = description.replace("\r", " ").replace("\n", " ")[:400]
    title = str(snippet.get("title") or "").replace("\r", " ").replace("\n", " ")
    tags_raw = snippet.get("tags") or []
    if isinstance(tags_raw, str):
        tags = tags_raw
    else:
        tags = "|".join(str(tag) for tag in tags_raw)

    like_count = _to_int(statistics.get("likeCount"))
    comment_count = _to_int(statistics.get("commentCount"))
    return {
        "video_id": video_id,
        "channel_id": snippet.get("channelId") or fallback_channel_id,
        "published_at": published_at,
        "title": title,
        "description": description,
        "tags": tags,
        "category_id": snippet.get("categoryId") or "",
        "duration": content_details.get("duration") or "",
        "view_count": view_count,
        "like_count": 0 if like_count is None else like_count,
        "comment_count": 0 if comment_count is None else comment_count,
    }


def fetch_video_items(client, video_ids):
    items = []
    for batch in chunked(video_ids, PAGE_SIZE):
        items.extend(client.list_videos(batch))
    return items


def check_quality_gate(posts):
    if len(posts) < QUALITY_MIN_POSTS:
        return False, "under_40_posts"
    dates = [parse_dt(post.get("published_at")) for post in posts]
    dates = [dt for dt in dates if dt is not None]
    if len(dates) < QUALITY_MIN_POSTS:
        return False, "under_40_posts"
    span = max(dates) - min(dates)
    if span < timedelta(days=QUALITY_MIN_SPAN_DAYS):
        return False, "under_365_day_span"
    return True, ""


def collect_channel_posts(client, channel, collection_date_dt, max_pages):
    video_ids = fetch_upload_video_ids(
        client,
        channel["uploads_playlist_id"],
        collection_date_dt,
        max_pages,
    )
    raw_items = fetch_video_items(client, video_ids)
    posts = []
    invalid_skipped = 0
    for item in raw_items:
        post = normalize_post(item, channel["channel_id"])
        if post is None:
            invalid_skipped += 1
            continue
        posts.append(post)
    passed, reason = check_quality_gate(posts)
    return posts, passed, reason, invalid_skipped


def build_creator_row(channel, posts):
    ordered = sorted(
        posts,
        key=lambda post: parse_dt(post.get("published_at")) or datetime.min.replace(tzinfo=timezone.utc),
    )
    return {
        "channel_id": channel["channel_id"],
        "title": channel["title"],
        "domain": channel["domain"],
        "subscriber_count": channel["subscriber_count"],
        "subscriber_band": channel["subscriber_band"],
        "video_count": channel["video_count"],
        "channel_created_at": channel["channel_created_at"],
        "uploads_playlist_id": channel["uploads_playlist_id"],
        "valid_posts": len(posts),
        "first_post_at": ordered[0]["published_at"],
        "last_post_at": ordered[-1]["published_at"],
    }


def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)
    os.replace(tmp_path, path)


def load_checkpoint(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_meta(state):
    creators = state.get("creators", [])
    counts_by_domain = {DOMAIN_GAMING: 0, DOMAIN_LIFESTYLE: 0}
    counts_by_band = {band: 0 for band in BAND_ORDER}
    for creator in creators:
        domain = creator.get("domain")
        if domain in counts_by_domain:
            counts_by_domain[domain] += 1
        band = creator.get("subscriber_band")
        if band in counts_by_band:
            counts_by_band[band] += 1
    drop_reasons = state.get("filter_drop_reasons", {})
    meta = {
        "collection_date": state.get("collection_date"),
        "queries": [spec["query"] for spec in state.get("queries", [])],
        "query_plan": state.get("queries", []),
        "search_calls": int(state.get("quota", {}).get("search_calls", 0)),
        "general_units": int(state.get("quota", {}).get("general_units", 0)),
        "quota_caps": {
            "max_search_calls": state.get("quota", {}).get("max_search_calls"),
            "max_units": state.get("quota", {}).get("max_units"),
        },
        "counts_by_domain": counts_by_domain,
        "counts_by_subscriber_band": counts_by_band,
        "filter_drop_reasons": dict(sorted(drop_reasons.items())),
        "total_creators": len(creators),
        "total_posts": len(state.get("posts", [])),
        "invalid_posts_skipped": int(state.get("invalid_posts_skipped", 0)),
    }
    return meta


def write_outputs(data_dir, state):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    creators = state.get("creators", [])
    posts = state.get("posts", [])

    with open(data_dir / "creators.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CREATOR_FIELDS)
        writer.writeheader()
        for row in creators:
            writer.writerow({field: row.get(field, "") for field in CREATOR_FIELDS})

    with gzip.open(data_dir / "posts.csv.gz", "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=POST_FIELDS)
        writer.writeheader()
        for row in posts:
            writer.writerow({field: row.get(field, "") for field in POST_FIELDS})

    meta = build_meta(state)
    with open(data_dir / "collection_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
        handle.write("\n")


def run_dry_run(args):
    env = parse_env_file(args.env_file)
    key = (os.environ.get("YOUTUBE_API_KEY") or env.get("YOUTUBE_API_KEY") or "").strip()
    plan = build_discovery_plan(args.max_search_calls)
    collection_date_dt = utc_now()
    published_after = format_utc(collection_date_dt - timedelta(days=DISCOVERY_LOOKBACK_DAYS))
    gaming_count = sum(1 for spec in plan if spec["domain"] == DOMAIN_GAMING)
    lifestyle_count = sum(1 for spec in plan if spec["domain"] == DOMAIN_LIFESTYLE)
    max_candidates = len(plan) * PAGE_SIZE
    channel_batches = (max_candidates + PAGE_SIZE - 1) // PAGE_SIZE
    per_channel_calls = args.max_pages_per_channel + (
        (args.max_pages_per_channel * PAGE_SIZE + PAGE_SIZE - 1) // PAGE_SIZE
    )
    estimated_units = channel_batches + args.target_channels * per_channel_calls

    print("DRY RUN: validation only; no network requests were made.")
    print(f"env_file: {args.env_file}")
    print(f"YOUTUBE_API_KEY: {'configured' if key else 'MISSING'}")
    print(f"collection_date_utc: {format_utc(collection_date_dt)}")
    print(f"published_after_utc: {published_after}")
    print("discovery_search: type=video relevanceLanguage=en")
    print(f"max_search_calls: {args.max_search_calls}")
    print(f"planned_search_calls: {len(plan)}")
    print(f"max_units: {args.max_units}")
    print(f"estimated_general_units_upper_bound: {estimated_units}")
    print(f"target_channels: {args.target_channels}")
    print(f"max_pages_per_channel: {args.max_pages_per_channel}")
    print(f"domain_split_queries: gaming_tech={gaming_count} lifestyle={lifestyle_count}")
    print(f"subscriber_bands: {', '.join(BAND_ORDER)}")
    print("queries:")
    for spec in plan:
        print(f"  - [{spec['domain']}] ({spec['band_hint']}, order={spec['order']}) {spec['query']}")
    if estimated_units > args.max_units:
        print("WARNING: estimated general units exceed --max-units; live run may stop at the cap.")
    if not key:
        print("WARNING: YOUTUBE_API_KEY is missing; live collection will fail until it is set.")
    return 0


def run_collection(args):
    if args.dry_run:
        return run_dry_run(args)

    api_key = load_api_key(args.env_file)
    data_dir = Path(args.data_dir)
    checkpoint_path = data_dir / "checkpoint.json"
    state = None
    if args.resume and checkpoint_path.exists():
        state = load_checkpoint(checkpoint_path)

    if state is None:
        collection_date_dt = utc_now()
        collection_date = format_utc(collection_date_dt)
        published_after = format_utc(collection_date_dt - timedelta(days=DISCOVERY_LOOKBACK_DAYS))
        queries = build_discovery_plan(args.max_search_calls)
        quota = QuotaTracker(args.max_search_calls, args.max_units)
        client = YouTubeClient(api_key, quota)

        domain_by_channel = {}
        candidate_ids = []
        seen = set()
        for spec in queries:
            found_ids = client.search_channels(
                spec["query"],
                order=spec.get("order", "relevance"),
                published_after=published_after,
            )
            for channel_id in found_ids:
                if channel_id not in seen:
                    seen.add(channel_id)
                    candidate_ids.append(channel_id)
                    domain_by_channel[channel_id] = spec["domain"]

        raw_items, missing_ids = fetch_channel_items(client, candidate_ids)
        drop_reasons = Counter()
        if missing_ids:
            drop_reasons["channel_not_returned"] += len(missing_ids)
        raw_by_id = {item.get("id"): item for item in raw_items if item.get("id")}
        ordered_items = [raw_by_id[cid] for cid in candidate_ids if cid in raw_by_id]
        filtered = filter_channels(ordered_items, collection_date_dt, domain_by_channel, drop_reasons)
        selected = select_balanced_channels(filtered, args.target_channels)

        state = {
            "version": 1,
            "collection_date": collection_date,
            "queries": queries,
            "stage": "selected",
            "selected_channels": selected,
            "processed_channel_ids": [],
            "creators": [],
            "posts": [],
            "filter_drop_reasons": dict(drop_reasons),
            "invalid_posts_skipped": 0,
            "quota": quota.to_dict(),
        }
        save_checkpoint(checkpoint_path, state)
    else:
        collection_date_dt = parse_dt(state.get("collection_date"))
        if collection_date_dt is None:
            raise RuntimeError("Checkpoint is missing a valid collection_date")

    if state.get("stage") != "completed":
        quota = QuotaTracker.from_dict(state["quota"], args.max_search_calls, args.max_units)
        client = YouTubeClient(api_key, quota)
        processed = set(state.get("processed_channel_ids", []))
        creators = state.setdefault("creators", [])
        posts = state.setdefault("posts", [])
        drop_reasons = Counter(state.get("filter_drop_reasons", {}))
        invalid_skipped = int(state.get("invalid_posts_skipped", 0))
        since_checkpoint = 0

        for channel in state.get("selected_channels", []):
            channel_id = channel["channel_id"]
            if channel_id in processed:
                continue
            channel_posts, passed, reason, invalid_added = collect_channel_posts(
                client,
                channel,
                collection_date_dt,
                args.max_pages_per_channel,
            )
            invalid_skipped += invalid_added
            processed.add(channel_id)
            state.setdefault("processed_channel_ids", []).append(channel_id)
            if passed:
                creators.append(build_creator_row(channel, channel_posts))
                posts.extend(channel_posts)
            else:
                drop_reasons[reason] += 1

            since_checkpoint += 1
            if since_checkpoint >= CHECKPOINT_EVERY:
                state["quota"] = quota.to_dict()
                state["filter_drop_reasons"] = dict(drop_reasons)
                state["invalid_posts_skipped"] = invalid_skipped
                save_checkpoint(checkpoint_path, state)
                since_checkpoint = 0

        state["quota"] = quota.to_dict()
        state["filter_drop_reasons"] = dict(drop_reasons)
        state["invalid_posts_skipped"] = invalid_skipped
        state["stage"] = "completed"
        save_checkpoint(checkpoint_path, state)

    write_outputs(data_dir, state)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description="Collect YouTube creator and post data for EnCode 2027 (Spend It Right)."
    )
    parser.add_argument("--max-search-calls", type=int, default=DEFAULT_MAX_SEARCH_CALLS)
    parser.add_argument("--max-units", type=int, default=DEFAULT_MAX_UNITS)
    parser.add_argument("--target-channels", type=int, default=DEFAULT_TARGET_CHANNELS)
    parser.add_argument("--max-pages-per-channel", type=int, default=DEFAULT_MAX_PAGES_PER_CHANNEL)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return run_collection(args)
    except (EnvError, QuotaExceededError, YouTubeAPIError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
