import copy
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.constants import (  # noqa: E402
    creator_spend_cap,
    price_per_post,
    validate_spending_plan,
)
from src.data.prepare_splits import compute_usual_result  # noqa: E402
from src.eval.baselines import (  # noqa: E402
    auditor_jump_baseline,
    generate_auditor_draws,
    last_month_growth_baseline,
    most_followed_baseline,
    random_trend_baseline,
    usual_result_baseline,
)
from src.eval.metrics import (  # noqa: E402
    compute_target,
    creator_bootstrap_ci,
    evaluate_influencer_intel,
    evaluate_spending_plan_date,
    evaluate_trend_scout_date,
)


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rules_of(violations):
    return [item["rule"] for item in violations]


def post(cid, index, published, views):
    return {
        "video_id": f"{cid}_v{index:03d}",
        "channel_id": cid,
        "published_at": iso(published),
        "title": f"{cid} title {index}",
        "description": f"{cid} description {index}",
        "tags": [f"tag_{cid}", f"tag_{index}"],
        "category_id": "20",
        "duration": "PT10M",
        "view_count": views,
    }


# ---------------------------------------------------------------- constants


def test_price_per_post_all_five_bands():
    assert price_per_post(0) == 5_000
    assert price_per_post(9_999) == 5_000
    assert price_per_post(10_000) == 12_000
    assert price_per_post(49_999) == 12_000
    assert price_per_post(50_000) == 40_000
    assert price_per_post(250_000 - 1) == 40_000
    assert price_per_post(250_000) == 120_000
    assert price_per_post(999_999) == 120_000
    assert price_per_post(1_000_000) == 300_000
    assert price_per_post(5_000_000) == 300_000
    for bad in (-1, -1000, 10.5, 10.0, True, "1000", None):
        with pytest.raises(ValueError):
            price_per_post(bad)


def test_cap_exact_for_default_and_dynamic_budget():
    assert creator_spend_cap() == 350_000
    assert creator_spend_cap(1_000_000) == 350_000
    assert creator_spend_cap(600_000) == 210_000
    assert float(creator_spend_cap(600_000)) == 210_000.0


def base_valid_plan():
    subs = {"A": 20_000, "B": 60_000, "C": 300_000, "D": 1_100_000}
    # prices: 12k, 40k, 120k, 300k -> 1 post each = 472,000 <= 1,000,000
    return {"A": 1, "B": 1, "C": 1, "D": 1}, subs


def test_valid_plan_has_no_violations_and_zero_post_is_allowed():
    allocations, subs = base_valid_plan()
    assert validate_spending_plan(allocations, subs) == []
    allocations_with_zero = dict(allocations)
    allocations_with_zero["A"] = 0
    # Only 3 backed creators remain -> min creators violation must fire.
    violations = validate_spending_plan(allocations_with_zero, subs)
    assert rules_of(violations) == ["min_backed_creators"]
    # Adding a zero allocation for an unbacked extra creator is valid.
    subs_extra = dict(subs, E=5_000)
    allocations_zero_all = {"A": 1, "B": 1, "C": 1, "D": 1, "E": 0}
    assert validate_spending_plan(allocations_zero_all, subs_extra) == []


def test_budget_exceeded_violation():
    subs = {"M1": 1_500_000, "A": 300_000, "B": 300_000, "C": 300_000}
    allocations = {"M1": 1, "A": 2, "B": 2, "C": 2}
    # 300k + 3*240k = 1,020,000 > 1,000,000; every other rule is satisfied.
    violations = validate_spending_plan(allocations, subs, budget=1_000_000)
    assert rules_of(violations) == ["budget_exceeded"]
    assert violations[0]["details"] == {"total_spend": 1_020_000, "budget": 1_000_000}


def test_min_backed_creators_violation():
    subs = {"A": 20_000, "B": 60_000, "C": 300_000}
    allocations = {"A": 1, "B": 1, "C": 1}
    violations = validate_spending_plan(allocations, subs)
    assert rules_of(violations) == ["min_backed_creators"]


def test_max_mega_creators_violation():
    subs = {"M1": 1_000_000, "M2": 2_500_000, "M3": 9_000_000, "S": 5_000}
    allocations = {"M1": 1, "M2": 1, "M3": 1, "S": 1}
    # 3*300k + 5k = 905k <= 1M; caps 300k <= 350k; 4 creators.
    violations = validate_spending_plan(allocations, subs)
    assert rules_of(violations) == ["max_mega_creators"]
    assert violations[0]["details"]["mega_backed_creators"] == 3
    # Exactly two mega creators is allowed.
    allocations_ok = {"M1": 1, "M2": 1, "S": 1, "S2": 1}
    subs_ok = dict(subs, S2=15_000)
    assert validate_spending_plan(allocations_ok, subs_ok) == []


def test_posts_out_of_range_and_non_integer_violations():
    subs = {"A": 12_000, "B": 12_000, "C": 12_000, "D": 12_000}
    violations = validate_spending_plan({"A": 4, "B": 1, "C": 1, "D": 1}, subs)
    assert rules_of(violations) == ["posts_out_of_range"]
    assert violations[0]["creator_id"] == "A"

    violations = validate_spending_plan({"A": -1, "B": 1, "C": 1, "D": 1}, subs)
    assert "posts_out_of_range" in rules_of(violations)

    for bad in (1.0, 1.5, True, "1", None):
        violations = validate_spending_plan({"A": bad, "B": 1, "C": 1, "D": 1}, subs)
        assert "posts_not_integer" in rules_of(violations)
        assert violations[0]["creator_id"] == "A"


def test_creator_cap_violation_default_and_dynamic_budget():
    subs = {"A": 300_000, "B": 12_000, "C": 12_000, "D": 12_000}
    # A gets 3 * 120k = 360k > 350k cap; spend total 375k <= 1M.
    allocations = {"A": 3, "B": 1, "C": 1, "D": 1}
    violations = validate_spending_plan(allocations, subs)
    assert rules_of(violations) == ["creator_cap_exceeded"]
    assert violations[0]["creator_id"] == "A"
    assert violations[0]["details"]["spend"] == 360_000
    assert violations[0]["details"]["cap"] == 350_000

    # Dynamic budget 600,000 -> cap 210,000. Two posts at 120k = 240k breaks
    # the dynamic cap while it was valid under the default cap.
    two_posts = {"A": 2, "B": 1, "C": 1, "D": 1}
    assert validate_spending_plan(two_posts, subs, budget=1_000_000) == []
    violations_dyn = validate_spending_plan(two_posts, subs, budget=600_000)
    assert rules_of(violations_dyn) == ["creator_cap_exceeded"]
    assert violations_dyn[0]["details"]["cap"] == 210_000
    assert violations_dyn[0]["details"]["spend"] == 240_000

    # One post at 120k is fine under the dynamic cap.
    one_post = {"A": 1, "B": 1, "C": 1, "D": 1}
    assert validate_spending_plan(one_post, subs, budget=600_000) == []

    # Exactly at the cap (175,000 needs price 5,000 * 35; use 5k creators):
    subs_small = {"A": 5_000, "B": 5_000, "C": 5_000, "D": 5_000}
    assert validate_spending_plan({"A": 3, "B": 3, "C": 3, "D": 3}, subs_small) == []
    # 3 posts at 120k was the only default-budget cap violation; exactly
    # 350,000 is tested via budget 1,000,000 * 0.35 == 350,000 below.
    assert creator_spend_cap(1_000_000) == 350_000


def test_validate_spending_plan_reports_multiple_violations_and_unknown_creator():
    subs = {"A": 1_100_000, "B": 1_100_000, "C": 1_100_000, "D": 5_000, "Z": 5_000}
    allocations = {"A": 1, "B": 1, "C": 1, "D": 5, "Q": 1}
    violations = validate_spending_plan(allocations, subs)
    rules = rules_of(violations)
    assert "posts_out_of_range" in rules
    assert "unknown_creator" in rules
    assert "max_mega_creators" in rules
    assert "min_backed_creators" not in rules  # A, B, C, D are backed
    assert all(
        set(item) == {"rule", "message", "creator_id", "details"}
        for item in violations
    )

    with pytest.raises(ValueError):
        validate_spending_plan({"A": 1}, {"A": -5})
    with pytest.raises(ValueError):
        validate_spending_plan({"A": 1}, {"A": 1000}, budget=0)
    with pytest.raises(ValueError):
        validate_spending_plan([], {"A": 1000})


# ------------------------------------------------------------------ metrics


def test_compute_target_uses_natural_log():
    assert compute_target(9, 0) == pytest.approx(np.log(10.0))
    assert compute_target(99, 99) == 0.0
    value = compute_target(999, 99)
    assert value == pytest.approx(np.log(1000.0 / 100.0))
    assert value == pytest.approx(np.log(10.0))
    assert compute_target(0, 0) == 0.0
    with pytest.raises(ValueError):
        compute_target(-1, 10)
    with pytest.raises(ValueError):
        compute_target(10, -1)
    with pytest.raises(ValueError):
        compute_target(float("nan"), 10)


def test_evaluate_influencer_intel_metrics_and_band():
    y_true = [1.0, 2.0, 3.0, 4.0]
    y_pred = [1.0, 2.0, 3.0, 5.0]
    y_low = [0.0, 1.0, 2.0, 3.0]
    y_high = [2.0, 3.0, 4.0, 5.0]
    result = evaluate_influencer_intel(y_true, y_pred, y_low, y_high)
    assert result["mae"] == pytest.approx(0.25)
    assert result["coverage"] == pytest.approx(1.0)
    assert result["mean_interval_width"] == pytest.approx(2.0)
    assert result["coverage_in_band"] is False
    assert result["n"] == 4

    # 8 of 10 covered -> exactly 0.80, inside [0.75, 0.85].
    true = [1.0] * 10
    low = [0.0] * 10
    high = [2.0] * 10
    high[8] = 0.5
    high[9] = 0.5
    result = evaluate_influencer_intel(true, [1.0] * 10, low, high)
    assert result["coverage"] == pytest.approx(0.8)
    assert result["coverage_in_band"] is True
    assert result["mae"] == 0.0

    # 7 of 10 covered -> 0.70, below the band.
    high_low = [2.0] * 7 + [0.5] * 3
    result = evaluate_influencer_intel(true, [1.0] * 10, low, high_low)
    assert result["coverage"] == pytest.approx(0.7)
    assert result["coverage_in_band"] is False

    with pytest.raises(ValueError):
        evaluate_influencer_intel([1.0], [1.0], [2.0], [0.0])
    with pytest.raises(ValueError):
        evaluate_influencer_intel([], [], [], [])
    with pytest.raises(ValueError):
        evaluate_influencer_intel([1.0, 2.0], [1.0], [0.0, 0.0], [2.0, 2.0])


def test_creator_bootstrap_ci_determinism_and_clear_win():
    creator_ids = ["C2", "C2", "C1", "C1", "C3"]
    baseline = [10.0, 10.0, 10.0, 10.0, 10.0]
    model = [1.0, 1.0, 1.0, 1.0, 1.0]
    first = creator_bootstrap_ci(creator_ids, baseline, model, n_boot=500, seed=42)
    second = creator_bootstrap_ci(creator_ids, baseline, model, n_boot=500, seed=42)
    assert first == second
    assert first["mean_improvement"] == pytest.approx(9.0)
    assert first["ci_low"] == pytest.approx(9.0)
    assert first["ci_high"] == pytest.approx(9.0)
    assert first["clear_win"] is True
    assert first["n_creators"] == 3
    assert first["n_posts"] == 5

    tied = creator_bootstrap_ci(creator_ids, baseline, baseline, n_boot=200, seed=7)
    assert tied["mean_improvement"] == 0.0
    assert tied["ci_low"] == 0.0
    assert tied["ci_high"] == 0.0
    assert tied["clear_win"] is False

    # Mixed scenario: creator-level resampling must produce a spread.
    mixed_ids = ["A", "A", "B", "B", "C", "C"]
    base_mixed = [5.0, 5.0, 1.0, 1.0, 10.0, 10.0]
    model_mixed = [4.0, 4.0, 1.0, 1.0, 1.0, 1.0]
    mixed = creator_bootstrap_ci(mixed_ids, base_mixed, model_mixed, n_boot=1000, seed=42)
    assert mixed["mean_improvement"] == pytest.approx(20.0 / 6.0)
    assert mixed["ci_low"] < mixed["ci_high"]
    assert mixed["ci_low"] <= mixed["mean_improvement"] <= mixed["ci_high"]
    # Order of input posts must not change the result.
    perm = [2, 5, 0, 3, 1, 4]
    mixed_perm = creator_bootstrap_ci(
        [mixed_ids[i] for i in perm],
        [base_mixed[i] for i in perm],
        [model_mixed[i] for i in perm],
        n_boot=1000,
        seed=42,
    )
    assert mixed_perm == mixed

    with pytest.raises(ValueError):
        creator_bootstrap_ci(["A"], [1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        creator_bootstrap_ci([], [], [])
    with pytest.raises(ValueError):
        creator_bootstrap_ci(["A"], [-1.0], [1.0])


def test_evaluate_trend_scout_date_top_20_percent_and_ties():
    growth = {
        "t1": 1.0,
        "t2": 5.0,
        "t3": 2.0,
        "t4": 9.0,
        "t5": 3.0,
        "t6": 0.5,
        "t7": 4.0,
        "t8": 7.0,
        "t9": 6.0,
        "t10": 8.0,
    }
    # N=10 -> ceil(2.0) = 2 -> t4 (9) and t10 (8).
    result = evaluate_trend_scout_date(["t4", "t10", "t1"], growth)
    assert result["hits"] == 2
    assert result["n_predicted"] == 3
    assert result["hit_rate"] == pytest.approx(2 / 3)
    assert result["top_k"] == 2
    assert result["n_eligible_topics"] == 10
    assert result["top_topics"] == ["t4", "t10"]

    # Unknown topics count as misses.
    miss = evaluate_trend_scout_date(["nope", "t6"], growth)
    assert miss["hits"] == 0

    # N=12 -> ceil(2.4) = 3.
    growth12 = {f"x{i:02d}": float(i) for i in range(12)}
    res12 = evaluate_trend_scout_date(["x11", "x10", "x09", "x00"], growth12)
    assert res12["top_k"] == 3
    assert res12["hits"] == 3
    assert res12["top_topics"] == ["x11", "x10", "x09"]

    # Ties at the cutoff are broken by ascending topic id.
    tie_growth = {"b": 5.0, "a": 5.0, "c": 1.0, "d": 1.0, "e": 1.0}
    # N=5 -> ceil(1.0) = 1 -> only "a" wins the tie.
    tie_result = evaluate_trend_scout_date(["a", "b"], tie_growth)
    assert tie_result["top_k"] == 1
    assert tie_result["top_topics"] == ["a"]
    assert tie_result["hits"] == 1

    with pytest.raises(ValueError):
        evaluate_trend_scout_date(["a"], {})
    with pytest.raises(ValueError):
        evaluate_trend_scout_date("t4", growth)
    with pytest.raises(ValueError):
        evaluate_trend_scout_date(["t4"], {"t4": float("nan")})


def test_evaluate_spending_plan_date_missing_posts_and_altered_zero_earnings():
    subs = {"A": 9_000, "B": 60_000, "C": 300_000, "D": 900_000}
    allocations = {"A": 3, "B": 1, "C": 1, "D": 2}
    start = datetime(2026, 10, 1, tzinfo=timezone.utc)
    future = {
        # Unsorted posts; only 2 of 3 allocated posts exist -> missing earns 0.
        "A": [
            post("A", 1, start + timedelta(days=10), 300),
            post("A", 0, start + timedelta(days=1), 100),
        ],
        "B": [post("B", 0, start + timedelta(days=2), 50)],
        "C": [post("C", 0, start + timedelta(days=3), 70)],
        "D": [post("D", 0, start + timedelta(days=4), 1000), post("D", 1, start + timedelta(days=5), 900)],
    }
    result = evaluate_spending_plan_date(allocations, subs, future, altered_creator_ids=["C"])
    assert result["valid"] is True
    assert result["violations"] == []
    # Costs: A 3*5k=15k, B 40k, C 120k, D 2*120k=240k -> 415k.
    assert result["total_spend"] == 415_000
    assert result["remaining_budget"] == 585_000
    assert result["backed_creators"] == 4

    # A earns first 2 chronologically: 100 + 300 (third missing = 0).
    assert result["per_creator"]["A"]["earned_views"] == pytest.approx(400.0)
    assert result["per_creator"]["A"]["future_posts_available"] == 2
    assert result["per_creator"]["A"]["spend"] == 15_000
    assert result["per_creator"]["B"]["earned_views"] == pytest.approx(50.0)
    # C is altered -> earns 0, but full cost is still counted.
    assert result["per_creator"]["C"]["altered"] is True
    assert result["per_creator"]["C"]["earned_views"] == 0.0
    assert result["per_creator"]["C"]["raw_earned_views"] == pytest.approx(70.0)
    assert result["per_creator"]["C"]["spend"] == 120_000
    # D is allocated 2 posts and exists twice.
    assert result["per_creator"]["D"]["earned_views"] == pytest.approx(1900.0)
    assert result["per_creator"]["D"]["spend"] == 240_000

    assert result["total_views"] == pytest.approx(400.0 + 50.0 + 0.0 + 1900.0)
    assert result["raw_total_views"] == pytest.approx(400.0 + 50.0 + 70.0 + 1900.0)
    assert result["views_per_spend"] == pytest.approx(2350.0 / 415_000)
    assert result["altered_creator_ids"] == ["C"]

    # A creator with zero future posts earns 0 while paying full cost.
    no_posts = evaluate_spending_plan_date(allocations, subs, {}, budget=1_000_000)
    assert no_posts["total_views"] == 0.0
    assert no_posts["total_spend"] == 415_000
    assert no_posts["views_per_spend"] == 0.0
    # Full cost for A's 3 posts is still counted even with 0 posts delivered.
    assert no_posts["per_creator"]["A"]["spend"] == 15_000


def test_evaluate_spending_plan_date_invalid_plan_and_plain_view_lists():
    subs = {"A": 20_000, "B": 60_000, "C": 300_000}  # only 3 creators
    allocations = {"A": 1, "B": 1, "C": 1}
    result = evaluate_spending_plan_date(
        allocations, subs, {"A": [10, 20], "B": [30], "C": [40]}
    )
    assert result["valid"] is False
    assert rules_of(result["violations"]) == ["min_backed_creators"]
    assert result["total_views"] == pytest.approx(80.0)
    assert result["total_spend"] == 172_000

    # Numeric lists preserve given order and take the first k.
    subs_ok = dict(subs, D=1_100_000)
    alloc_ok = {"A": 1, "B": 1, "C": 1, "D": 1}
    res = evaluate_spending_plan_date(
        alloc_ok, subs_ok, {"A": [10, 20], "B": [30], "C": [40], "D": [50, 60]}
    )
    # A takes first = 10; D takes first = 50.
    assert res["per_creator"]["A"]["earned_views"] == pytest.approx(10.0)
    assert res["per_creator"]["D"]["earned_views"] == pytest.approx(50.0)
    assert res["valid"] is True


# ---------------------------------------------------------------- baselines


def test_usual_result_baseline_uses_training_quantiles_only():
    train = [float(i) for i in range(1, 11)]  # 1..10
    result = usual_result_baseline(train, 4)
    assert result["prediction"] == 0.0
    assert np.allclose(result["y_pred"], [0.0, 0.0, 0.0, 0.0])
    assert result["q10"] == pytest.approx(1.9)
    assert result["q90"] == pytest.approx(9.1)
    assert np.allclose(result["y_low"], [1.9] * 4)
    assert np.allclose(result["y_high"], [9.1] * 4)
    assert result["n_train"] == 10
    assert result["n_posts"] == 4
    assert usual_result_baseline(train, 0)["y_pred"].size == 0
    with pytest.raises(ValueError):
        usual_result_baseline([], 3)
    with pytest.raises(ValueError):
        usual_result_baseline([1.0, 2.0], -1)


def test_last_month_growth_baseline_formula_and_ranking():
    prev_4w = {"A": 5, "B": 0, "C": 0, "D": 10, "E": 1}
    prev_8w_to_4w = {"A": 0, "B": 0, "C": 5, "D": 10, "E": 0}
    # Growth: A=10/5=2.0, B=5/5=1.0, C=5/10=0.5, D=15/15=1.0, E=6/5=1.2
    result = last_month_growth_baseline(prev_4w, prev_8w_to_4w)
    assert result == ["A", "E", "B", "D", "C"]
    assert last_month_growth_baseline(prev_4w, prev_8w_to_4w, top_n=2) == ["A", "E"]

    # Topics present only in one window default the other count to 0.
    only_new = last_month_growth_baseline({"new": 3}, {})
    assert only_new == ["new"]
    only_old = last_month_growth_baseline({}, {"old": 3})
    assert only_old == ["old"]

    # Top 10 truncation with ties broken by ascending topic id.
    many = {f"t{i:02d}": 1 for i in range(15)}
    result_many = last_month_growth_baseline(many, many)
    assert len(result_many) == 10
    assert result_many == [f"t{i:02d}" for i in range(10)]

    with pytest.raises(ValueError):
        last_month_growth_baseline({"A": -1}, {})


def test_random_trend_baseline_exact_expectation_and_seeded_mc():
    result = random_trend_baseline(50, n_picks=10, n_trials=4000, seed=42)
    assert result["expected_hits"] == pytest.approx(2.0)
    assert result["expected_out_of"] == 10
    assert result["top_k"] == 10
    assert result["n_eligible_topics"] == 50
    assert result["monte_carlo_mean"] == pytest.approx(2.0, abs=0.15)
    assert result["monte_carlo_mean"] != 2.0  # Monte Carlo is not hardcoded
    again = random_trend_baseline(50, n_picks=10, n_trials=4000, seed=42)
    assert again == result
    other_seed = random_trend_baseline(50, n_picks=10, n_trials=4000, seed=7)
    assert other_seed["monte_carlo_mean"] != result["monte_carlo_mean"]
    with pytest.raises(ValueError):
        random_trend_baseline(5, n_picks=10)


# ------------------------------------------------------ Campaign Auditor


def make_auditor_fixture(n_creators=60, posts_per_creator=20, views=100):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    creators_posts = {}
    creator_domains = {}
    for c in range(n_creators):
        cid = f"C{c:03d}"
        creator_domains[cid] = "gaming_tech" if c % 2 == 0 else "lifestyle"
        posts = []
        for i in range(posts_per_creator):
            published = start + timedelta(days=7 * i)
            entry = post(cid, i, published, views)
            entry["title"] = f"{cid} title {i}"
            entry["description"] = f"{cid} description {i}"
            entry["tags"] = [f"tag_{cid}", f"tag_{i}"]
            entry["category_id"] = "20" if c % 2 == 0 else "26"
            posts.append(entry)
        creators_posts[cid] = posts
    return creators_posts, creator_domains


def test_generate_auditor_draws_counts_determinism_and_no_mutation():
    creators_posts, creator_domains = make_auditor_fixture()
    snapshot = copy.deepcopy(creators_posts)
    draws = generate_auditor_draws(
        creators_posts, creator_domains, n_draws=20, sample_size=50, seed=1001
    )
    assert creators_posts == snapshot  # original input never mutated
    assert len(draws) == 20
    for index, draw in enumerate(draws):
        assert draw["draw_index"] == index
        assert len(draw["creator_ids"]) == 50
        assert len(set(draw["creator_ids"])) == 50
        assert set(draw["posts_by_creator"]) == set(draw["creator_ids"])
        assert len(draw["altered_creator_ids"]) == 10
        assert set(draw["altered_creator_ids"]) <= set(draw["creator_ids"])
        assert draw["alteration_counts"] == {
            "spike": 3,
            "deletion": 3,
            "topic_swap": 4,
        }
        types = [details["type"] for details in draw["alterations"].values()]
        assert types.count("spike") == 3
        assert types.count("deletion") == 3
        assert types.count("topic_swap") == 4
        assert set(draw["alterations"]) == set(draw["altered_creator_ids"])

    again = generate_auditor_draws(
        creators_posts, creator_domains, n_draws=20, sample_size=50, seed=1001
    )
    assert again == draws  # deterministic
    other = generate_auditor_draws(
        creators_posts, creator_domains, n_draws=1, sample_size=50, seed=7
    )
    assert other[0]["altered_creator_ids"] != draws[0]["altered_creator_ids"]

    with pytest.raises(ValueError):
        generate_auditor_draws(creators_posts, creator_domains, sample_size=5)
    with pytest.raises(ValueError):
        generate_auditor_draws(creators_posts, creator_domains, sample_size=61)


def test_generate_auditor_draws_alteration_semantics():
    creators_posts, creator_domains = make_auditor_fixture()
    draws = generate_auditor_draws(
        creators_posts, creator_domains, n_draws=2, sample_size=50, seed=1001
    )
    for draw in draws:
        altered_ids = set(draw["altered_creator_ids"])
        for cid, details in draw["alterations"].items():
            original = creators_posts[cid]
            current = draw["posts_by_creator"][cid]
            original_by_id = {p["video_id"]: p for p in original}
            if details["type"] == "spike":
                start = datetime.strptime(
                    details["window_start_utc"], "%Y-%m-%dT%H:%M:%SZ"
                ).replace(tzinfo=timezone.utc)
                end = datetime.strptime(
                    details["window_end_utc"], "%Y-%m-%dT%H:%M:%SZ"
                ).replace(tzinfo=timezone.utc)
                assert end - start == timedelta(days=14)
                affected = [
                    p["video_id"]
                    for p in original
                    if start <= datetime.strptime(
                        p["published_at"], "%Y-%m-%dT%H:%M:%SZ"
                    ).replace(tzinfo=timezone.utc) < end
                ]
                assert len(affected) >= 2
                assert details["affected_post_ids"] == affected
                assert details["affected_count"] == len(affected)
                assert len(current) == len(original)
                for orig, cur in zip(original, current):
                    expected = (
                        orig["view_count"] * 5
                        if orig["video_id"] in affected
                        else orig["view_count"]
                    )
                    assert cur["view_count"] == expected
                    assert cur["title"] == orig["title"]
            elif details["type"] == "deletion":
                assert len(original) >= 2
                original_ids = [p["video_id"] for p in original]
                kept_ids = [p["video_id"] for p in current]
                deleted_ids = details["deleted_post_ids"]
                assert deleted_ids
                assert details["deleted_count"] == len(deleted_ids)
                assert [pid for pid in original_ids if pid not in set(deleted_ids)] == kept_ids
                original_dts = [
                    datetime.strptime(p["published_at"], "%Y-%m-%dT%H:%M:%SZ").replace(
                        tzinfo=timezone.utc
                    )
                    for p in original
                ]
                span = max(original_dts) - min(original_dts)
                start = datetime.strptime(
                    details["window_start_utc"], "%Y-%m-%dT%H:%M:%SZ"
                ).replace(tzinfo=timezone.utc)
                end = datetime.strptime(
                    details["window_end_utc"], "%Y-%m-%dT%H:%M:%SZ"
                ).replace(tzinfo=timezone.utc)
                assert details["history_span_seconds"] == pytest.approx(span.total_seconds())
                assert details["stretch_seconds"] == pytest.approx(span.total_seconds() / 3)
                assert (end - start).total_seconds() == pytest.approx(span.total_seconds() / 3)
                inside = [
                    p["video_id"]
                    for p, dt in zip(original, original_dts)
                    if start <= dt <= end
                ]
                assert inside == deleted_ids
                # Deleted posts are absent from output; kept ones untouched.
                assert len(current) == len(original) - len(deleted_ids)
                for orig in original:
                    if orig["video_id"] not in set(deleted_ids):
                        assert orig in current
            else:
                assert details["type"] == "topic_swap"
                assert details["target_domain"] == creator_domains[cid]
                donor = details["donor_creator_id"]
                assert donor != cid
                assert creator_domains[donor] != creator_domains[cid]
                assert len(details["swapped_post_ids"]) == 5
                assert len(details["donor_post_ids"]) == 5
                target_sorted = sorted(original, key=lambda p: (p["published_at"], p["video_id"]))
                current_by_id = {p["video_id"]: p for p in current}
                original_last5 = target_sorted[-5:]
                donor_last5 = sorted(
                    creators_posts[donor], key=lambda p: (p["published_at"], p["video_id"])
                )[-5:]
                assert details["swapped_post_ids"] == [p["video_id"] for p in original_last5]
                assert details["donor_post_ids"] == [p["video_id"] for p in donor_last5]
                for target_post, donor_post in zip(original_last5, donor_last5):
                    cur = current_by_id[target_post["video_id"]]
                    for field in ("title", "description", "tags", "category_id"):
                        assert cur[field] == donor_post[field]
                    assert cur["view_count"] == target_post["view_count"]
                    assert cur["published_at"] == target_post["published_at"]
                for orig in original:
                    if orig["video_id"] not in set(details["swapped_post_ids"]):
                        assert original_by_id[orig["video_id"]] in current
                # Content actually changed for the swapped posts.
                assert current_by_id[target_sorted[-1]["video_id"]]["title"] != target_sorted[-1]["title"]

        # Creators in the sample that were not altered are unchanged copies.
        for cid in draw["creator_ids"]:
            if cid not in altered_ids:
                assert draw["posts_by_creator"][cid] == creators_posts[cid]
                assert draw["posts_by_creator"][cid] is not creators_posts[cid]


def test_auditor_jump_baseline_exact_score_and_spike_detection():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    # 12 weekly posts: first 10 have 100 views, last 2 have 500 views.
    posts = [post("X", i, start + timedelta(days=7 * i), 100) for i in range(10)]
    posts.append(post("X", 10, start + timedelta(days=70), 500))
    posts.append(post("X", 11, start + timedelta(days=77), 500))
    result = auditor_jump_baseline({"X": posts})
    assert result["flagged_creator_ids"] == ["X"]
    assert result["jumps"]["X"] == pytest.approx(500.0 / 101.0)

    # Compare with the shared leak-free usual-result helper.
    dates = [p["published_at"] for p in posts]
    views = [p["view_count"] for p in posts]
    expected_pair = min(
        500.0 / (compute_usual_result(dates, views, dates[10]) + 1.0),
        500.0 / (compute_usual_result(dates, views, dates[11]) + 1.0),
    )
    assert result["jumps"]["X"] == pytest.approx(expected_pair)

    # Creators with fewer than 10 prior posts are handled as jump 0.0.
    few = [post("F", i, start + timedelta(days=7 * i), 1000 * (i + 1)) for i in range(3)]
    single = [post("S", 0, start, 100)]
    result_edge = auditor_jump_baseline({"X": posts, "F": few, "S": single})
    assert result_edge["jumps"]["F"] == 0.0
    assert result_edge["jumps"]["S"] == 0.0
    assert result_edge["flagged_creator_ids"] == ["X", "F", "S"]


def make_spike_detectable_fixture(n_creators=60):
    # First 12 posts are 21 days apart (no 14-day window holds 2 of them), so
    # every spike window falls in the later weekly region where all creators
    # already have >= 10 prior posts and the usual result is defined.
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    offsets = [21 * i for i in range(12)] + [250 + 7 * i for i in range(12)]
    creators_posts = {}
    creator_domains = {}
    for c in range(n_creators):
        cid = f"C{c:03d}"
        creator_domains[cid] = "gaming_tech" if c % 2 == 0 else "lifestyle"
        posts = []
        for i, offset in enumerate(offsets):
            entry = post(cid, i, start + timedelta(days=offset), 100)
            entry["tags"] = [f"tag_{cid}", f"tag_{i}"]
            entry["category_id"] = "20" if c % 2 == 0 else "26"
            posts.append(entry)
        creators_posts[cid] = posts
    return creators_posts, creator_domains


def test_auditor_jump_baseline_catches_generated_spikes():
    creators_posts, creator_domains = make_spike_detectable_fixture(n_creators=60)
    draws = generate_auditor_draws(
        creators_posts, creator_domains, n_draws=1, sample_size=50, seed=1001
    )
    draw = draws[0]
    result = auditor_jump_baseline(draw["posts_by_creator"])
    assert result["creator_count"] == 50
    assert result["flagged_count"] == 10
    assert len(result["flagged_creator_ids"]) == 10
    spike_ids = sorted(
        cid for cid, details in draw["alterations"].items() if details["type"] == "spike"
    )
    assert len(spike_ids) == 3
    for cid in spike_ids:
        assert cid in result["flagged_creator_ids"]
        assert result["jumps"][cid] > 4.9
    # Ranking is sorted by descending jump, tie-break by creator id.
    ranking = result["ranking"]
    keys = [(-row["jump"], row["creator_id"]) for row in ranking]
    assert keys == sorted(keys)


# ------------------------------------------------------- Most-Followed


def test_most_followed_baseline_two_pass_allocation_exact():
    subs = {
        "mega": 2_000_000,  # 300k, cap 350k -> max 1 post
        "a": 300_000,  # 120k
        "b": 300_000,
        "c": 300_000,
        "d": 300_000,
        "small": 5_000,  # 5k
    }
    allocations = most_followed_baseline(list(subs), subs, budget=1_000_000)
    # Pass 1: mega, a, b, c, d (120k each), small -> 300+4*120+5 = 785k.
    # Pass 2: a 2nd (120k -> 905k), small 2nd (5k -> 910k).
    # Pass 3: small 3rd (5k -> 915k); nothing else fits the cap/remaining.
    assert allocations == {"mega": 1, "a": 2, "b": 1, "c": 1, "d": 1, "small": 3}
    assert validate_spending_plan(allocations, subs, budget=1_000_000) == []
    total_spend = sum(
        posts * price_per_post(subs[cid]) for cid, posts in allocations.items()
    )
    assert total_spend == 915_000

    # Tie-break: equal subscriber counts sort by ascending creator id.
    tie_subs = {"z": 300_000, "y": 300_000, "x": 12_000, "w": 12_000}
    tie = most_followed_baseline(list(tie_subs), tie_subs, budget=600_000)
    # Budget 600k -> cap 210k. z and y get 1 post each (240k total = 120k each
    # under the cap); x and w get 3 posts each (36k each); total 312k.
    assert tie == {"z": 1, "y": 1, "x": 3, "w": 3}
    assert validate_spending_plan(tie, tie_subs, budget=600_000) == []


def test_most_followed_baseline_respects_mega_limit_and_dynamic_cap():
    subs = {
        "m1": 1_000_000,
        "m2": 1_100_000,
        "m3": 1_200_000,
        "a": 300_000,
        "b": 300_000,
        "c": 300_000,
        "d": 300_000,
    }
    allocations = most_followed_baseline(list(subs), subs, budget=1_000_000)
    # Sorted desc: m3, m2, m1, a, b, c, d. Pass 1 buys m3 and m2 (600k); m1 is
    # skipped (mega limit 2); a/b/c buy 120k each (960k); d skipped (remaining
    # 40k < 120k). Pass 2 fits nothing.
    assert allocations == {"m3": 1, "m2": 1, "a": 1, "b": 1, "c": 1}
    assert "m1" not in allocations
    assert validate_spending_plan(allocations, subs, budget=1_000_000) == []

    # Dynamic budget 600,000 -> cap 210,000 -> 300k-sub creators get max 1 post.
    subs_dyn = {f"c{i}": 300_000 for i in range(6)}
    allocations_dyn = most_followed_baseline(list(subs_dyn), subs_dyn, budget=600_000)
    assert allocations_dyn == {"c0": 1, "c1": 1, "c2": 1, "c3": 1, "c4": 1}
    assert validate_spending_plan(allocations_dyn, subs_dyn, budget=600_000) == []

    # Unknown eligible creator or invalid subscriber count raises.
    with pytest.raises(ValueError):
        most_followed_baseline(["nope"], subs)
    with pytest.raises(ValueError):
        most_followed_baseline(["a"], {"a": -10})
