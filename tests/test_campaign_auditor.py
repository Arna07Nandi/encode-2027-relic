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
    apply_deletion, apply_spike, apply_swap, make_auditor_fixture, post,
)
from src.eval.baselines import generate_auditor_draws  # noqa: E402
from src.models.campaign_auditor import (  # noqa: E402
    CampaignAuditorModel, deletion_score, spike_score, topic_swap_score,
)


def when(p):
    return datetime.fromisoformat(p["published_at"].replace("Z", "+00:00"))


def test_auditor_signals():
    creators_posts, _ = make_auditor_fixture(n_creators=6)
    clean = copy.deepcopy(creators_posts["C000"])
    donor = creators_posts["C001"]
    spike_posts = copy.deepcopy(clean)
    apply_spike(spike_posts)
    deletion_posts = apply_deletion(copy.deepcopy(clean))
    swap_posts = copy.deepcopy(clean)
    apply_swap(swap_posts, donor)
    clean_spike = spike_score(clean, views_only=0)["spike_score"]
    spike_spike = spike_score(spike_posts, views_only=0)["spike_score"]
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


def test_spike_sustained():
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
    hidden=copy.deepcopy(clean)
    for p in hidden:p["like_count"]=0
    for i in(10,11):hidden[i]["view_count"]*=5
    assert spike_score(hidden,views_only=False)["local_min_vpl_lift"]==0
    grow=copy.deepcopy(clean)
    for i,p in enumerate(grow):p["view_count"]=1000+80*i;p["like_count"]=50
    bump=copy.deepcopy(clean)
    for p in bump:p["view_count"]=1000;p["like_count"]=50
    for i in(10,11):bump[i]["view_count"]=5000
    assert spike_score(bump,views_only=False)["local_step_boxcar"]>spike_score(grow,views_only=False)["local_step_boxcar"]
    assert spike_score(bump,views_only=False)["local_min_vpl_lift"]>spike_score(grow,views_only=False)["local_min_vpl_lift"]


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


def test_noisy_or_bounds():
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
