"""Tests for Trend Scout (Agent 2) and Campaign Auditor (Agent 3)."""
import copy
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.baselines import generate_auditor_draws  # noqa: E402
from src.models.campaign_auditor import (  # noqa: E402
    CampaignAuditorModel,
    deletion_score,
    spike_score,
    topic_swap_score,
)
from src.models.trend_scout import (  # noqa: E402
    MIN_ELIGIBLE_TOPICS,
    TrendScoutModel,
    build_topic_vocab,
    panel_features_at,
)


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def post(cid, index, published, views, tags=(), title=None, category="20", likes=5, comments=1):
    return {
        "video_id": f"{cid}_{index:04d}",
        "channel_id": cid,
        "published_at": iso(published) if isinstance(published, datetime) else published,
        "title": title if title is not None else f"topic words {cid} {index}",
        "description": f"description {cid} {index}",
        "tags": list(tags),
        "category_id": category,
        "duration": "PT10M",
        "view_count": views,
        "like_count": likes,
        "comment_count": comments,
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


def test_topic_vocab_deterministic_creator_filter_and_order_independent():
    posts, topic_names, _ = make_trend_fixture()
    vocab_a = build_topic_vocab(posts, top_k=40, min_creators=5)
    vocab_b = build_topic_vocab(list(reversed(posts)), top_k=40, min_creators=5)
    assert vocab_a == vocab_b
    assert len(vocab_a) == 40
    # Single-creator tokens must not enter the vocabulary.
    sparse = [post("X", i, datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i), 10, tags=["unique_creator_tag"]) for i in range(6)]
    assert "unique_creator_tag" not in build_topic_vocab(sparse + posts, top_k=40, min_creators=5)
    with pytest.raises(ValueError):
        build_topic_vocab(posts, top_k=10)


def test_trend_scout_zero_leakage_and_seven_day_view_lag():
    posts, _, start = make_trend_fixture(n_creators=12, n_weeks=20, n_topics=40)
    vocab = build_topic_vocab(posts, top_k=40, min_creators=5)
    t = start + timedelta(days=7 * 16)
    before = [dict(p) for p in posts if datetime.fromisoformat(p["published_at"].replace("Z", "+00:00")) < t]
    baseline = panel_features_at(t, before, vocab)
    assert baseline["eligible_topics"]

    # Mutating future posts (>= t) must not alter features at date t.
    mutated_future = copy.deepcopy(posts)
    for p in mutated_future:
        dt = datetime.fromisoformat(p["published_at"].replace("Z", "+00:00"))
        if dt >= t:
            p["view_count"] = 9_999_999.0
            p["title"] = "brand new future title words"
            p["tags"] = ["futuretag1", "futuretag2"]
    after_future = panel_features_at(t, mutated_future, vocab)
    assert after_future == baseline

    # View changes inside the 7-day lag window must not alter view features.
    lagged = copy.deepcopy(before)
    for p in lagged:
        dt = datetime.fromisoformat(p["published_at"].replace("Z", "+00:00"))
        if t - timedelta(days=7) <= dt < t:
            p["view_count"] = 555_555.0
    after_lag = panel_features_at(t, lagged, vocab)
    assert after_lag["eligible_topics"] == baseline["eligible_topics"]
    for topic in baseline["eligible_topics"]:
        for name in ("demand_pull_lift", "demand_pull_lift_delta", "log_median_views_4w"):
            assert after_lag["features"][topic][name] == pytest.approx(
                baseline["features"][topic][name]
            )
        assert after_lag["features"][topic]["prev_4w"] == baseline["features"][topic]["prev_4w"]


def test_trend_scout_fit_predict_save_load_and_ignores_after_train_end(tmp_path):
    posts, _, start = make_trend_fixture()
    train_end = start + timedelta(days=7 * 40)
    model = TrendScoutModel(top_k=40, min_creators=5).fit(posts, train_end)
    assert len(model.topics_) == 40
    assert len(model.snapshot_dates_) > 0
    assert all(t + timedelta(days=28) <= train_end for t in model.snapshot_dates_)
    assert len(model.snapshot_dates_) >= 5

    # Appending mutated tuning-window posts must not change the trained model.
    noisy = copy.deepcopy(posts)
    for p in noisy:
        if datetime.fromisoformat(p["published_at"].replace("Z", "+00:00")) >= train_end:
            p["view_count"] = 1.0
    tuning_post = post("Z", 0, train_end + timedelta(days=1), 10_000.0, tags=["brandnewtopic"])
    model_again = TrendScoutModel(top_k=40, min_creators=5).fit(noisy + [tuning_post], train_end)
    assert model_again.topics_ == model.topics_
    assert model_again.snapshot_dates_ == model.snapshot_dates_

    t = start + timedelta(days=7 * 37)
    before = [p for p in posts if datetime.fromisoformat(p["published_at"].replace("Z", "+00:00")) < t]
    pred = model.predict_growth(t, before)
    assert len(pred["eligible_topics"]) >= MIN_ELIGIBLE_TOPICS
    assert set(pred["predicted_growth"]) == set(pred["eligible_topics"])
    assert all(v > 0 for v in pred["predicted_growth"].values())
    top10 = model.predict_top10(t, before)
    assert len(top10) == 10 and len(set(top10)) == 10
    assert set(top10) <= set(pred["eligible_topics"])

    path = tmp_path / "trend_scout.json"
    model.save(path)
    loaded = TrendScoutModel.load(path)
    pred_loaded = loaded.predict_growth(t, before)
    assert pred_loaded["eligible_topics"] == pred["eligible_topics"]
    for topic in pred["eligible_topics"]:
        assert pred_loaded["predicted_log_growth"][topic] == pytest.approx(
            pred["predicted_log_growth"][topic], rel=1e-9, abs=1e-9
        )
    assert loaded.predict_top10(t, before) == top10



def make_auditor_fixture(n_creators=60, posts_per_creator=20, start=None):
    if start is None:
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    creators_posts = {}
    creator_domains = {}
    for c in range(n_creators):
        cid = f"C{c:03d}"
        domain = "gaming_tech" if c % 2 == 0 else "lifestyle"
        creator_domains[cid] = domain
        category = "20" if domain == "gaming_tech" else "26"
        words = ("console games controller review", "makeup skincare routine haul")[c % 2]
        posts = []
        for i in range(posts_per_creator):
            published = start + timedelta(days=7 * i)
            base_views = 1000.0 + 10.0 * ((c + i) % 7)
            entry = post(
                cid,
                i,
                published,
                base_views,
                tags=[f"channel{c:03d}", words.split()[0], words.split()[1]],
                title=f"{words} {cid} episode {i}",
                category=category,
                likes=50,
                comments=10,
            )
            posts.append(entry)
        creators_posts[cid] = posts
    return creators_posts, creator_domains


def _apply_synthetic_spike(posts):
    for p in posts[10:12]:
        p["view_count"] = p["view_count"] * 5.0


def _apply_synthetic_deletion(posts):
    # Remove the middle third of the history span to create one giant gap.
    start = datetime.fromisoformat(posts[0]["published_at"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(posts[-1]["published_at"].replace("Z", "+00:00"))
    stretch = (end - start) / 3
    return [
        p
        for p in posts
        if not (
            start + stretch
            <= datetime.fromisoformat(p["published_at"].replace("Z", "+00:00"))
            <= start + 2 * stretch
        )
    ]


def _apply_synthetic_swap(posts, donor_posts):
    for target, donor in zip(posts[-5:], donor_posts[-5:]):
        for field in ("title", "description", "tags", "category_id"):
            target[field] = copy.deepcopy(donor[field])


def test_campaign_auditor_signals_detect_alterations_and_views_only():
    creators_posts, _ = make_auditor_fixture(n_creators=6)
    clean = copy.deepcopy(creators_posts["C000"])
    donor = creators_posts["C001"]

    spike_posts = copy.deepcopy(clean)
    _apply_synthetic_spike(spike_posts)
    deletion_posts = _apply_synthetic_deletion(copy.deepcopy(clean))
    swap_posts = copy.deepcopy(clean)
    _apply_synthetic_swap(swap_posts, donor)

    clean_spike = spike_score(clean, views_only=False)["spike_score"]
    spike_spike = spike_score(spike_posts, views_only=False)["spike_score"]
    assert spike_spike > clean_spike * 1.5
    full = spike_score(spike_posts, views_only=False)
    views_only = spike_score(spike_posts, views_only=True)
    assert full["spike_score"] == pytest.approx(views_only["spike_score"])
    assert views_only["engagement_mismatch_score"] == 0.0
    assert full["engagement_mismatch_score"] > 0.0

    clean_del = deletion_score(clean)["deletion_score"]
    assert deletion_score(deletion_posts)["deletion_score"] > clean_del * 1.5

    clean_swap = topic_swap_score(clean)["topic_swap_score"]
    swap_swap = topic_swap_score(swap_posts)["topic_swap_score"]
    assert swap_swap > clean_swap + 0.15


def test_campaign_auditor_model_scores_draws_no_mutation_and_views_only_ablation():
    creators_posts, creator_domains = make_auditor_fixture()
    train_draws = generate_auditor_draws(
        creators_posts, creator_domains, n_draws=2, sample_size=50, seed=2025
    )
    test_draws = generate_auditor_draws(
        creators_posts, creator_domains, n_draws=1, sample_size=50, seed=1001
    )
    draw = test_draws[0]
    snapshot = copy.deepcopy(draw["posts_by_creator"])

    full_model = CampaignAuditorModel(views_only=False).fit(train_draws)
    views_model = CampaignAuditorModel(views_only=True).fit(train_draws)
    scored_full = full_model.score_draw(draw["posts_by_creator"])
    assert draw["posts_by_creator"] == snapshot  # inputs never mutated
    scored_views = views_model.score_draw(draw["posts_by_creator"])
    assert draw["posts_by_creator"] == snapshot

    assert len(scored_full) == 50
    flagged = [cid for cid, item in scored_full.items() if item["flagged"]]
    assert len(flagged) == 10
    for cid, item in scored_full.items():
        assert 0.0 <= item["risk_score"] <= 1.0
        assert item["primary_reason"] in {"spike", "deletion", "topic_swap", "clean"}
        assert {"spike_score", "deletion_score", "topic_swap_score"} <= set(item)
        assert item["flagged"] == (item["primary_reason"] != "clean")
    assert all(item["engagement_mismatch_score"] == 0.0 for item in scored_views.values())

    altered = set(draw["altered_creator_ids"])
    hits_full = len(set(flagged) & altered)
    hits_views = len(
        {cid for cid, item in scored_views.items() if item["flagged"]} & altered
    )
    assert hits_full >= 6
    assert hits_views >= 5
    for cid in altered:
        assert scored_views[cid]["spike_score"] == pytest.approx(
            scored_full[cid]["spike_score"]
        )

    again = full_model.score_draw(draw["posts_by_creator"])
    assert again == scored_full
    ranked = sorted(scored_full, key=lambda cid: (-scored_full[cid]["risk_score"], cid))
    assert set(flagged) == {cid for cid in ranked[:10]}
    assert sorted(flagged) == sorted(cid for cid in scored_full if scored_full[cid]["flagged"])
