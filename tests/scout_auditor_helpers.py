"""Shared deterministic fixtures for tests/test_scout_auditor.py."""
import copy
from datetime import datetime, timedelta, timezone


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def post(cid, index, published, views, tags=(), title=None, category="20",
         likes=5, comments=1, duration="PT10M"):
    return {
        "video_id": f"{cid}_{index:04d}", "channel_id": cid,
        "published_at": iso(published) if isinstance(published, datetime) else published,
        "title": title if title is not None else f"topic words {cid} {index}",
        "description": f"description {cid} {index}", "tags": list(tags),
        "category_id": category, "duration": duration, "view_count": views,
        "like_count": likes, "comment_count": comments,
    }


def make_trend_fixture(n_creators=20, n_weeks=40, n_topics=40):
    start = datetime(2025, 1, 6, tzinfo=timezone.utc)
    topic_names = [f"topic{i:02d}" for i in range(n_topics)]
    posts = []
    for c in range(n_creators):
        cid = f"C{c:03d}"
        for week in range(n_weeks):
            dt = start + timedelta(days=7 * week)
            picked = [topic_names[(week * 4 + j + c) % n_topics] for j in range(4)]
            views = 1000.0 + 20.0 * week + 50.0 * (week % 5) + 7.0 * c
            posts.append(post(cid, week, dt, views, tags=picked))
    return posts, topic_names, start


def make_auditor_fixture(n_creators=60, posts_per_creator=20, start=None):
    if start is None:
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    creators_posts, creator_domains = {}, {}
    for c in range(n_creators):
        cid = f"C{c:03d}"
        domain = "gaming_tech" if c % 2 == 0 else "lifestyle"
        creator_domains[cid] = domain
        category = "20" if domain == "gaming_tech" else "26"
        words = ("console games controller review", "makeup skincare routine haul")[c % 2]
        posts = []
        for i in range(posts_per_creator):
            base_views = 1000.0 + 10.0 * ((c + i) % 7)
            posts.append(post(
                cid, i, start + timedelta(days=7 * i), base_views,
                tags=[f"channel{c:03d}", words.split()[0], words.split()[1]],
                title=f"{words} {cid} episode {i}", category=category, likes=50, comments=10,
            ))
        creators_posts[cid] = posts
    return creators_posts, creator_domains


def apply_spike(posts, indices=range(10, 12), factor=5.0):
    for i in indices:
        posts[i]["view_count"] *= factor


def apply_deletion(posts):
    start = datetime.fromisoformat(posts[0]["published_at"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(posts[-1]["published_at"].replace("Z", "+00:00"))
    stretch = (end - start) / 3
    return [
        p for p in posts
        if not (start + stretch <= datetime.fromisoformat(
            p["published_at"].replace("Z", "+00:00")) <= start + 2 * stretch)
    ]


def apply_swap(posts, donor_posts):
    for target, donor in zip(posts[-5:], donor_posts[-5:]):
        for field in ("title", "description", "tags", "category_id"):
            target[field] = copy.deepcopy(donor[field])
