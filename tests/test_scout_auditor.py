"""Tests for Trend Scout (Agent 2) and Campaign Auditor (Agent 3)."""
import copy, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scout_auditor_helpers import (  # noqa: E402
    apply_deletion, apply_spike, apply_swap, make_auditor_fixture, make_trend_fixture, post,
)
from src.eval.baselines import generate_auditor_draws  # noqa: E402
from src.models.campaign_auditor import (  # noqa: E402
    CampaignAuditorModel, deletion_score, spike_score, topic_swap_score,
)
from src.models.trend_scout import (  # noqa: E402
    MIN_ELIGIBLE_TOPICS, TrendScoutModel, build_topic_vocab, panel_features_at,
)


def when(p):
    return datetime.fromisoformat(p["published_at"].replace("Z", "+00:00"))


def test_topic_vocab_deterministic_creator_filter_and_order_independent():
    posts, _topics, _start = make_trend_fixture()
    vocab_a = build_topic_vocab(posts, top_k=40, min_creators=5)
    vocab_b = build_topic_vocab(list(reversed(posts)), top_k=40, min_creators=5)
    assert vocab_a == vocab_b and len(vocab_a) == 40
    sparse = [post("X", i, datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i),
                   10, tags=["uniquetag"]) for i in range(6)]
    assert "uniquetag" not in build_topic_vocab(sparse + posts, top_k=40, min_creators=5)
    with pytest.raises(ValueError):
        build_topic_vocab(posts, top_k=10)


def test_vocab_filter_removes_filler_prefers_tags_and_title_fallback():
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


def test_trend_scout_zero_leakage_and_seven_day_view_lag():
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


def test_trend_scout_fit_predict_save_load_and_ignores_after_train_end(tmp_path):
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


def test_campaign_auditor_signals_detect_alterations_and_views_only():
    creators_posts, _ = make_auditor_fixture(n_creators=6)
    clean = copy.deepcopy(creators_posts["C000"])
    donor = creators_posts["C001"]
    spike_posts = copy.deepcopy(clean)
    apply_spike(spike_posts)
    deletion_posts = apply_deletion(copy.deepcopy(clean))
    swap_posts = copy.deepcopy(clean)
    apply_swap(swap_posts, donor)
    clean_spike = spike_score(clean, views_only=False)["spike_score"]
    spike_spike = spike_score(spike_posts, views_only=False)["spike_score"]
    assert spike_spike > clean_spike * 1.5
    full = spike_score(spike_posts, views_only=False)
    views_only = spike_score(spike_posts, views_only=True)
    assert full["spike_score"] == pytest.approx(views_only["spike_score"])
    assert views_only["engagement_mismatch_score"] == 0.0
    assert full["engagement_mismatch_score"] > 0.0
    assert views_only["window_min_vpl_excess"] == 0.0
    assert views_only["window_median_vpl_excess"] == 0.0
    assert full["window_min_vpl_excess"] > 0.0
    assert deletion_score(deletion_posts)["deletion_score"] > deletion_score(clean)["deletion_score"] * 1.5
    assert topic_swap_score(swap_posts)["topic_swap_score"] > topic_swap_score(clean)["topic_swap_score"] + 0.15


def test_spike_sustained_window_vs_single_viral_hit_and_format_split():
    creators_posts, _ = make_auditor_fixture(n_creators=2)
    clean = copy.deepcopy(creators_posts["C000"])
    sustained_posts = copy.deepcopy(clean)
    apply_spike(sustained_posts)
    single_posts = copy.deepcopy(clean)
    apply_spike(single_posts, indices=[10], factor=20.0)
    sustained = spike_score(sustained_posts, views_only=True)
    single = spike_score(single_posts, views_only=True)
    assert sustained["window_min_view_lift"] > 1.0
    assert single["window_min_view_lift"] < 0.05
    assert sustained["window_min_view_lift"] > single["window_min_view_lift"] + 1.0
    mixed = copy.deepcopy(clean)
    for i, p in enumerate(mixed):
        p["duration"], p["view_count"] = ("PT30S", 50.0) if i < 10 else ("PT10M", 5000.0)
    mixed_spike = spike_score(mixed, views_only=True)
    assert mixed_spike["n_windows"] > 0
    assert mixed_spike["window_min_view_lift"] < 0.05


def test_deletion_local_missing_and_interior_gap_signals():
    creators_posts, _ = make_auditor_fixture(n_creators=2)
    clean = creators_posts["C000"]
    deletion = apply_deletion(copy.deepcopy(clean))
    cdel, ddel = deletion_score(clean), deletion_score(deletion)
    assert ddel["local_missing_posts"] > cdel["local_missing_posts"] + 0.5
    assert ddel["gap_span_x_missing"] > cdel["gap_span_x_missing"]
    assert ddel["interior_max_gap_fraction"] > cdel["interior_max_gap_fraction"]
    first_gap = copy.deepcopy(clean)
    t0 = when(clean[0])
    first_gap[0] = post("C000", 0, t0 - timedelta(days=120), clean[0]["view_count"],
                        tags=clean[0]["tags"], title=clean[0]["title"])
    fg = deletion_score(first_gap)
    assert fg["max_gap_fraction"] > cdel["max_gap_fraction"]
    assert fg["interior_max_gap_fraction"] < 0.04
    assert fg["interior_max_gap_fraction"] < ddel["interior_max_gap_fraction"]


def _sample_draws(n_train=2):
    creators_posts, creator_domains = make_auditor_fixture()
    train_draws = generate_auditor_draws(
        creators_posts, creator_domains, n_draws=n_train, sample_size=50, seed=2025
    )
    draw = generate_auditor_draws(
        creators_posts, creator_domains, n_draws=1, sample_size=50, seed=1001
    )[0]
    return train_draws, draw


def test_campaign_auditor_model_scores_draws_no_mutation_and_views_only_ablation():
    train_draws, draw = _sample_draws()
    snapshot = copy.deepcopy(draw["posts_by_creator"])
    full_model = CampaignAuditorModel(views_only=False).fit(train_draws)
    views_model = CampaignAuditorModel(views_only=True).fit(train_draws)
    scored_full = full_model.score_draw(draw["posts_by_creator"])
    assert draw["posts_by_creator"] == snapshot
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
    flagged_views = {cid for cid, item in scored_views.items() if item["flagged"]}
    assert len(set(flagged) & altered) >= 6
    assert len(flagged_views & altered) >= 5
    for cid in altered:
        assert scored_views[cid]["spike_score"] == pytest.approx(scored_full[cid]["spike_score"])
    assert full_model.score_draw(draw["posts_by_creator"]) == scored_full
    ranked = sorted(scored_full, key=lambda cid: (-scored_full[cid]["risk_score"], cid))
    assert set(flagged) == set(ranked[:10])


def test_noisy_or_probability_bounds_and_primary_reason():
    train_draws, draw = _sample_draws()
    scored = CampaignAuditorModel().fit(train_draws).score_draw(draw["posts_by_creator"])
    assert len(scored) == 50
    for item in scored.values():
        ps, pd, pt = (item["spike_probability"], item["deletion_probability"],
                      item["topic_swap_probability"])
        for prob in (ps, pd, pt):
            assert 0.0 <= prob <= 1.0
        expected = 1.0 - (1.0 - ps) * (1.0 - pd) * (1.0 - pt)
        assert item["risk_score"] == pytest.approx(expected, abs=1e-12)
        assert 0.0 <= item["risk_score"] <= 1.0
        probs = {"spike": ps, "deletion": pd, "topic_swap": pt}
        assert item["head_probabilities"] == pytest.approx(probs)
        if item["flagged"]:
            assert item["primary_reason"] in probs
            assert probs[item["primary_reason"]] == max(probs.values())
        else:
            assert item["primary_reason"] == "clean"
