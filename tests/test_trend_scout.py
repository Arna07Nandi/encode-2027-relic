import copy, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scout_auditor_helpers import make_trend_fixture, post  # noqa: E402
from src.models.trend_scout import (  # noqa: E402
    MIN_ELIGIBLE_TOPICS, TrendScoutModel, build_topic_vocab, panel_features_at,
)


def when(p):
    return datetime.fromisoformat(p["published_at"].replace("Z", "+00:00"))


def test_vocab_deterministic():
    posts, _topics, _start = make_trend_fixture()
    vocab_a = build_topic_vocab(posts, top_k=40, min_creators=5)
    vocab_b = build_topic_vocab(list(reversed(posts)), top_k=40, min_creators=5)
    assert vocab_a == vocab_b and len(vocab_a) == 40
    sparse = [post("X", i, datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i),
                   10, tags=["uniquetag"]) for i in range(6)]
    assert "uniquetag" not in build_topic_vocab(sparse + posts, top_k=40, min_creators=5)
    with pytest.raises(ValueError):
        build_topic_vocab(posts, top_k=10)


def test_vocab_filter():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    posts = []
    for c in range(6):
        cid = f"F{c}"
        posts += [
            post(cid, 0, start + timedelta(days=c), 100,
                 tags=["Mechanical Keyboard", "pc", "best review 2025"],
                 title="completely ignored title token"),
            post(cid, 1, start + timedelta(days=c + 1), 100, tags=[],
                 title="gaming laptop setup guide"),
            post(cid, 2, start + timedelta(days=c + 2), 100, tags=["ab", "abc"],
                 title="can not get one two"),
        ]
    vocab = build_topic_vocab(posts, top_k=40, min_creators=5)
    for filler in ("best", "review", "2025", "guide", "can", "not", "one", "two",
                   "get", "title", "ignored", "completely", "ab"):
        assert filler not in vocab
    for token in ("mechanical", "keyboard", "mechanical keyboard", "pc", "abc",
                  "gaming", "laptop", "gaming laptop"):
        assert token in vocab


def test_trend_leakage():
    posts, _topics, start = make_trend_fixture(n_creators=12, n_weeks=20, n_topics=40)
    vocab = build_topic_vocab(posts, top_k=40, min_creators=5)
    t = start + timedelta(days=7 * 16)
    before = [dict(p) for p in posts if when(p) < t]
    baseline = panel_features_at(t, before, vocab)
    assert baseline["eligible_topics"]
    mutated_future = copy.deepcopy(posts)
    for p in mutated_future:
        if when(p) >= t:
            p["view_count"], p["title"] = 9_999_999.0, "brand new future title words"
            p["tags"] = ["futuretag1", "futuretag2"]
    assert panel_features_at(t, mutated_future, vocab) == baseline
    lagged = copy.deepcopy(before)
    for p in lagged:
        if t - timedelta(days=7) <= when(p) < t:
            p["view_count"] = 555_555.0
    after_lag = panel_features_at(t, lagged, vocab)
    assert after_lag["eligible_topics"] == baseline["eligible_topics"]
    for topic in baseline["eligible_topics"]:
        for name in ("demand_pull_lift", "demand_pull_lift_delta", "log_median_views_4w"):
            assert after_lag["features"][topic][name] == pytest.approx(
                baseline["features"][topic][name]
            )
        assert after_lag["features"][topic]["prev_4w"] == baseline["features"][topic]["prev_4w"]


def test_trend_fit(tmp_path):
    posts, _topics, start = make_trend_fixture()
    train_end = start + timedelta(days=7 * 40)
    model = TrendScoutModel(top_k=40, min_creators=5).fit(posts, train_end)
    assert len(model.topics_) == 40 and len(model.snapshot_dates_) >= 5
    assert all(t + timedelta(days=28) <= train_end for t in model.snapshot_dates_)
    noisy = copy.deepcopy(posts)
    for p in noisy:
        if when(p) >= train_end:
            p["view_count"] = 1.0
    tuning_post = post("Z", 0, train_end + timedelta(days=1), 10_000.0, tags=["brandnewtopic"])
    model_again = TrendScoutModel(top_k=40, min_creators=5).fit(noisy + [tuning_post], train_end)
    assert model_again.topics_ == model.topics_
    assert model_again.snapshot_dates_ == model.snapshot_dates_
    t = start + timedelta(days=7 * 37)
    before = [p for p in posts if when(p) < t]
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
