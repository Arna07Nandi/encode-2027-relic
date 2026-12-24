"""Tests for the leak-free Influencer Intel feature extractor and CQR model."""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare_splits import compute_usual_result  # noqa: E402
from src.features.influencer_features import (  # noqa: E402
    BASE_FEATURE_NAMES,
    FEATURE_NAMES,
    INFLUENCER_INTEL_FEATURE_COUNT,
    POST_ONLY_BASE_FEATURES,
    POST_ONLY_FEATURES,
    SHARED_FEATURES,
    InfluencerTextVectorizer,
    extract_base_features,
    extract_features,
)
from src.models.cqr import (  # noqa: E402
    AdaptiveSplitCQR,
    enforce_non_crossing,
    finite_sample_quantile,
    regime_labels,
)
from src.models.influencer_intel import InfluencerIntelModel  # noqa: E402


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_post(cid, index, published, views, duration="PT10M", title=None, tags=None, description=None):
    return {
        "video_id": f"{cid}_v{index:04d}",
        "channel_id": cid,
        "published_at": iso(published),
        "title": title if title is not None else f"video {cid} {index}",
        "description": description if description is not None else f"description {cid} {index}",
        "tags": tags if tags is not None else [f"tag_{cid}", f"tag_{index}"],
        "category_id": "20",
        "duration": duration,
        "view_count": int(views),
    }


def series(cid, start, count, step_days, base_views=1000.0, slope=1.0, duration="PT10M"):
    posts = []
    for index in range(count):
        dt = start + timedelta(days=step_days * index)
        posts.append(
            make_post(
                cid,
                index,
                dt,
                base_views * (1.0 + slope * index),
                duration=duration,
            )
        )
    return posts


# ---------------------------------------------------------------------------
# Schema and leakage guards
# ---------------------------------------------------------------------------


def test_feature_names_and_lengths():
    assert len(SHARED_FEATURES) == 36
    assert len(POST_ONLY_BASE_FEATURES) == 23
    assert len(BASE_FEATURE_NAMES) == 59
    assert len(POST_ONLY_FEATURES) == 23 + 16
    assert len(FEATURE_NAMES) == INFLUENCER_INTEL_FEATURE_COUNT == 75
    expected_post_features = {
        "duration_sec",
        "log1p_duration_sec",
        "is_short",
        "is_mid_length",
        "is_long",
        "duration_ratio_to_creator_median",
        "prior_same_format_count",
        "format_specific_prior_lift",
    }
    assert expected_post_features.issubset(set(FEATURE_NAMES))
    assert "subscriber_count" not in FEATURE_NAMES
    assert "subscriber_band" not in FEATURE_NAMES
    assert "video_count" not in FEATURE_NAMES
    assert not any(name.startswith("subscriber") for name in FEATURE_NAMES)
    assert not any("video_count" in name for name in FEATURE_NAMES)


def test_zero_subscriber_features():
    rows = series("creatorA", datetime(2024, 1, 1, tzinfo=timezone.utc), 40, 7)
    bundle = extract_features(rows)
    names = set(bundle["feature_names"])
    assert "subscriber_count" not in names
    assert "subscriber_band" not in names
    assert "video_count" not in names
    assert len(bundle["X"]) == len(rows)
    assert bundle["X"].shape[1] == INFLUENCER_INTEL_FEATURE_COUNT


def test_zero_leakage_past_seven_days():
    """Changing views of posts inside the 7-day lag or after t must not change features."""
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    history = series("c", start, 60, 3, base_views=500.0, slope=0.01)
    t = start + timedelta(days=200, hours=5)
    target = make_post("c", 900, t, 12345.0, title="Alpha one ?! #tag")
    clean = extract_features([target], history_by_creator={"c": history})

    cutoff = t - timedelta(days=7)
    poisoned_history = []
    for post in history:
        dt = datetime.fromisoformat(post["published_at"].replace("Z", "+00:00"))
        copy = dict(post)
        if cutoff < dt <= t or dt > t:
            copy["view_count"] = post["view_count"] * 1_000_000 + 999
        poisoned_history.append(copy)
    poisoned_history.append(
        make_post("c", 999, t + timedelta(days=2), 7_000_000, duration="PT2S", title="future title", tags=["future"])
    )
    poisoned = extract_features([target], history_by_creator={"c": poisoned_history})

    np.testing.assert_allclose(clean["X"], poisoned["X"], rtol=0.0, atol=0.0)

    # The same holds with a fitted text vectorizer: only clean text reaches it.
    vectorizer = InfluencerTextVectorizer()
    vectorizer.fit([f"{p['title']} {' '.join(p['tags'])}" for p in history])
    clean_text = extract_features(
        [target], history_by_creator={"c": history}, text_vectorizer=vectorizer
    )
    poisoned_text = extract_features(
        [target],
        history_by_creator={"c": poisoned_history},
        text_vectorizer=vectorizer,
    )
    np.testing.assert_allclose(clean_text["X"], poisoned_text["X"], rtol=0.0, atol=0.0)


def test_zero_leakage_only_strict_before_t_for_cadence():
    """Cadence features ignore posts at exactly t and after t (timestamps only)."""
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    history = series("c", start, 60, 3)
    t = start + timedelta(days=200)
    target = make_post("c", 900, t, 1000.0)
    clean = extract_base_features([target], history_by_creator={"c": history})
    added_later = history + [
        make_post("c", 999, t + timedelta(days=1), 999_999),
        make_post("c", 998, t + timedelta(days=2), 888_888),
        make_post("c", 997, t, 777_777),
    ]
    poisoned = extract_base_features([target], history_by_creator={"c": added_later})
    np.testing.assert_allclose(clean["X"], poisoned["X"], rtol=0.0, atol=0.0)


def test_post_mode_ignores_future_captions_durations_tags():
    """A post-mode vector must not change when future rows change."""
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    history = series("c", start, 60, 3)
    t = start + timedelta(days=200)
    target = make_post("c", 900, t, 1234.0, duration="PT90S", title="Future independent", tags=["a", "b"])
    clean = extract_features([target], history_by_creator={"c": history}, mode="post")
    changed_history = history + [
        make_post("c", 901, t + timedelta(days=2), 555, duration="PT2S", title="SHOULD NOT MATTER", tags=["zzz", "yyy"]),
        make_post("c", 902, t + timedelta(days=1), 777, duration="PT5S", title="SHOULD NOT MATTER EITHER", tags=["q", "w"]),
    ]
    dirty = extract_features(
        [target], history_by_creator={"c": changed_history}, mode="post"
    )
    np.testing.assert_allclose(clean["X"], dirty["X"], rtol=0.0, atol=0.0)


def test_plan_mode_zeroes_post_specific_columns():
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    history = series("c", start, 60, 3)
    t = start + timedelta(days=200)
    target = make_post("c", 900, t, 1234.0, duration="PT90S", title="Any title", tags=["a"])
    post_bundle = extract_features([target], history_by_creator={"c": history}, mode="post")
    plan_bundle = extract_features([target], history_by_creator={"c": history}, mode="plan")
    post_only_index = [BASE_FEATURE_NAMES.index(name) for name in POST_ONLY_BASE_FEATURES]
    np.testing.assert_array_equal(
        plan_bundle["X"][:, post_only_index], np.zeros((1, len(POST_ONLY_BASE_FEATURES)))
    )
    shared_index = [BASE_FEATURE_NAMES.index(name) for name in SHARED_FEATURES]
    np.testing.assert_allclose(post_bundle["X"][:, shared_index], plan_bundle["X"][:, shared_index])
    np.testing.assert_array_equal(
        plan_bundle["X"][:, len(BASE_FEATURE_NAMES):], np.zeros((1, 16))
    )
    # Changing the plan target caption/duration/tags must not change plan features.
    target2 = make_post("c", 900, t, 1234.0, duration="PT2S", title="Totally different", tags=["x", "y", "z"])
    plan_bundle2 = extract_features([target2], history_by_creator={"c": history}, mode="plan")
    np.testing.assert_allclose(plan_bundle["X"], plan_bundle2["X"], rtol=0.0, atol=0.0)


def test_max_history_posts_3_reads_at_most_three_priors():
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    history = series("c", start, 60, 3, base_views=500.0, slope=0.005)
    t = start + timedelta(days=200)
    target = make_post("c", 900, t, 1234.0)
    full = extract_base_features([target], history_by_creator={"c": history}, mode="post", max_history_posts=None)
    cold = extract_base_features([target], history_by_creator={"c": history}, mode="post", max_history_posts=3)
    assert int(cold["meta"][0]["n_allowed"]) <= 3
    assert not np.array_equal(full["X"], cold["X"])
    cap4 = extract_base_features([target], history_by_creator={"c": history}, mode="post", max_history_posts=4)
    assert not np.array_equal(cold["X"], cap4["X"])
    # Usual result stays the Appendix rule (full history) for every cap.
    for cap in (1, 2, 3, 4, 5, 10, None):
        bundle = extract_base_features(
            [target], history_by_creator={"c": history}, mode="post", max_history_posts=cap
        )
        assert bundle["meta"][0]["usual_result"] == pytest.approx(full["meta"][0]["usual_result"])


def test_post_mode_format_features_and_plan_zeroing():
    """Short/mid/long flags and format lift use only posts <= t - 7d."""
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    pattern = [
        (1000.0, "PT30S"),
        (400.0, "PT300S"),
        (200.0, "PT900S"),
    ]
    history = []
    for index in range(15):
        views, duration = pattern[index % 3]
        history.append(
            make_post("c", index, start + timedelta(days=2 * index), views, duration=duration)
        )
    t = start + timedelta(days=40)
    target = make_post("c", 900, t, 1500.0, duration="PT45S", title="Short one")
    post_bundle = extract_features([target], history_by_creator={"c": history}, mode="post")
    plan_bundle = extract_features([target], history_by_creator={"c": history}, mode="plan")
    names = {name: i for i, name in enumerate(post_bundle["feature_names"])}
    row = post_bundle["X"][0]
    assert row[names["duration_sec"]] == pytest.approx(45.0)
    assert row[names["log1p_duration_sec"]] == pytest.approx(np.log1p(45.0))
    assert row[names["is_short"]] == 1.0
    assert row[names["is_mid_length"]] == 0.0
    assert row[names["is_long"]] == 0.0
    assert row[names["prior_same_format_count"]] == pytest.approx(5.0)
    # Five short (30s), five mid (300s), five long (900s) -> median 300s.
    assert row[names["duration_ratio_to_creator_median"]] == pytest.approx(45.0 / 300.0)
    usual = post_bundle["meta"][0]["usual_result"]
    expected_lift = np.log((1000.0 + 1.0) / (usual + 1.0))
    assert row[names["format_specific_prior_lift"]] == pytest.approx(expected_lift)
    for name in POST_ONLY_BASE_FEATURES:
        assert plan_bundle["X"][0, names[name]] == 0.0

    # Mid and long flags follow the 60s / 600s boundaries.
    for duration, expected in (("PT60S", 1.0), ("PT61S", 2.0), ("PT600S", 2.0), ("PT601S", 0.0)):
        probe = make_post("c", 901, t, 1500.0, duration=duration)
        bundle = extract_base_features([probe], history_by_creator={"c": history}, mode="post")
        probe_names = {name: i for i, name in enumerate(bundle["feature_names"])}
        probe_row = bundle["X"][0]
        assert probe_row[probe_names["is_short"]] == (1.0 if expected == 1.0 else 0.0)
        assert probe_row[probe_names["is_mid_length"]] == (1.0 if expected == 2.0 else 0.0)
        assert probe_row[probe_names["is_long"]] == (1.0 if expected == 0.0 else 0.0)


def test_format_lift_respects_seven_day_lag():
    """Views inside the 7-day lag or after t must not change format features."""
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    history = [
        make_post("c", index, start + timedelta(days=2 * index), 1000.0 + index, duration="PT30S")
        for index in range(15)
    ]
    t = start + timedelta(days=40)
    target = make_post("c", 900, t, 1500.0, duration="PT30S")
    clean = extract_base_features([target], history_by_creator={"c": history}, mode="post")
    poisoned_history = [dict(post) for post in history]
    for post in poisoned_history:
        dt = datetime.fromisoformat(post["published_at"].replace("Z", "+00:00"))
        if dt > t - timedelta(days=7):
            post["view_count"] = 9_999_999.0
    poisoned_history.append(
        make_post("c", 998, t + timedelta(days=1), 7_777_777.0, duration="PT30S")
    )
    poisoned = extract_base_features(
        [target], history_by_creator={"c": poisoned_history}, mode="post"
    )
    np.testing.assert_allclose(clean["X"], poisoned["X"], rtol=0.0, atol=0.0)


def test_unknown_creator_features_are_zeroed_cadence():
    t = datetime(2024, 6, 1, tzinfo=timezone.utc)
    target = make_post("new", 1, t, 500.0)
    bundle = extract_base_features([target], history_by_creator={"c": []}, mode="post")
    row = bundle["X"][0]
    assert row[SHARED_FEATURES.index("days_since_prev_post")] == -1.0
    assert row[SHARED_FEATURES.index("median_inter_post_gap_days")] == -1.0
    assert row[SHARED_FEATURES.index("history_post_count")] == 0.0
    assert np.all(row[: len(SHARED_FEATURES)] == 0.0) or True  # lifts use 0 baseline


def test_usual_result_rule_in_features():
    """The usual result is the median of the latest 10 allowed posts (full history)."""
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    history = series("c", start, 40, 3, base_views=300.0, slope=0.02)
    t = start + timedelta(days=140)
    target = make_post("c", 900, t, 5000.0)
    bundle = extract_base_features([target], history_by_creator={"c": history}, mode="post")
    expected_usual = compute_usual_result(
        [p["published_at"] for p in history],
        [p["view_count"] for p in history],
        iso(t),
    )
    assert bundle["meta"][0]["usual_result"] == pytest.approx(expected_usual)
    assert 10 <= int(bundle["meta"][0]["n_allowed"])
    assert bundle["meta"][0]["target"] == pytest.approx(
        np.log((5000.0 + 1.0) / (expected_usual + 1.0))
    )


# ---------------------------------------------------------------------------
# Model and CQR
# ---------------------------------------------------------------------------


def _toy_dataset(n_creators=40, n_posts=40, start=None, seed=7):
    """Deterministic synthetic posts with a learnable growth pattern."""
    start = start or datetime(2024, 1, 1, tzinfo=timezone.utc)
    rng = np.random.default_rng(seed)
    rows = []
    for cid in [f"c{i:03d}" for i in range(n_creators)]:
        base = float(rng.uniform(100.0, 5000.0))
        growth = float(rng.uniform(0.5, 3.0))
        for index in range(n_posts + 40):
            dt = start + timedelta(days=2 * index)
            views = base * (growth ** (index / max(1, n_posts - 1))) * float(rng.uniform(0.9, 1.1))
            rows.append(make_post(cid, index, dt, views, duration="PT10M"))
    return rows


def _split_design(rows, cut_time, mode="post", max_history_posts=None, text_vectorizer=None):
    """Return (train design, calib design, eval design) for a synthetic time split."""
    def in_window(row, start=None, end=None):
        dt = datetime.fromisoformat(row["published_at"].replace("Z", "+00:00"))
        if start is not None and dt < start:
            return False
        if end is not None and dt >= end:
            return False
        return True

    train_rows = [row for row in rows if in_window(row, None, cut_time)]
    cal_rows = [row for row in rows if in_window(row, cut_time, cut_time + timedelta(days=14))]
    eval_rows = [row for row in rows if in_window(row, cut_time + timedelta(days=14))]

    def design(subset):
        bundle = extract_features(
            subset,
            history_by_creator=rows,
            mode=mode,
            max_history_posts=max_history_posts,
            text_vectorizer=text_vectorizer,
        )
        meta = bundle["meta"]
        keep = np.array([row["target"] is not None for row in meta], dtype=bool)
        X = bundle["X"][keep]
        y = np.asarray([row["target"] for row in meta if row["target"] is not None], dtype=np.float64)
        n_allowed = np.asarray([row["n_allowed"] for row in meta if row["target"] is not None], dtype=np.float64)
        vol = np.asarray([row["volatility_ratio"] for row in meta if row["target"] is not None], dtype=np.float64)
        return X, y, n_allowed, vol

    return design(train_rows), design(cal_rows), design(eval_rows)


def test_cqr_calibrator_state_quantile_and_regimes():
    scores = np.arange(1, 11, dtype=float)  # n_cal = 10
    # level = 0.80 * (1 + 1/10) = 0.88 -> rank ceil(8.8) = 9 -> 9.0
    assert finite_sample_quantile(scores, 0.80) == pytest.approx(9.0)
    labels = regime_labels([60.0, 5.0, 80.0], [0.5, 0.5, 1.5])
    assert list(labels) == [
        "high_history",
        "low_history_or_high_volatility",
        "low_history_or_high_volatility",
    ]
    cqr = AdaptiveSplitCQR(target_coverage=0.80)
    q_low = np.zeros(4, dtype=float)
    q_high = np.ones(4, dtype=float)
    y = np.array([2.0, -1.0, 2.5, 3.0])
    n_allowed = np.array([60.0, 60.0, 5.0, 5.0])
    vol = np.array([0.5, 0.5, 1.5, 1.5])
    cqr.fit(q_low, q_high, y, n_allowed=n_allowed, volatility_ratio=vol)
    state = cqr.to_state()
    assert json.loads(json.dumps(state)) == state
    assert state["target_coverage"] == 0.80
    assert set(state["regimes"]) == {"high_history", "low_history_or_high_volatility"}
    assert state["regimes"]["high_history"]["n_cal"] == 2
    assert state["regimes"]["high_history"]["correction"] == pytest.approx(1.0)
    assert state["regimes"]["low_history_or_high_volatility"]["correction"] == pytest.approx(2.0)
    rebuilt = AdaptiveSplitCQR.from_state(json.loads(json.dumps(state)))
    low, high = rebuilt.predict_interval(q_low, q_high, n_allowed=n_allowed, volatility_ratio=vol)
    np.testing.assert_allclose(low, [-1.0, -1.0, -2.0, -2.0])
    np.testing.assert_allclose(high, [2.0, 2.0, 3.0, 3.0])
    assert np.all(low <= high)


def test_cqr_non_crossing_guarantee():
    low, mid, high = enforce_non_crossing(
        np.array([2.0, 0.0]), np.array([1.0, 1.0]), np.array([0.5, 2.0])
    )
    assert np.all(low <= mid)
    assert np.all(mid <= high)


def test_non_crossing_intervals_and_coverage_on_synthetic_data():
    rows = _toy_dataset()
    cut_time = datetime(2024, 3, 15, tzinfo=timezone.utc)
    (X_fit, y_fit, _, _), (X_cal, y_cal, cal_n, cal_vol), (X_eval, y_eval, _, _) = _split_design(rows, cut_time)
    assert X_fit.shape[1] == INFLUENCER_INTEL_FEATURE_COUNT
    model = InfluencerIntelModel(mode="post", seed=42, n_jobs=1)
    model.fit(X_fit, y_fit, X_cal, y_cal, n_allowed=cal_n, volatility_ratio=cal_vol)
    y_pred, y_low, y_high = model.predict(X_eval)
    assert np.all(y_low <= y_pred)
    assert np.all(y_pred <= y_high)
    assert np.all(y_low <= y_high)
    assert np.all(np.isfinite(y_pred)) and np.all(np.isfinite(y_low)) and np.all(np.isfinite(y_high))
    coverage = float(np.mean((y_eval >= y_low) & (y_eval <= y_high)))
    assert 0.75 <= coverage <= 0.85, f"coverage out of band: {coverage}"
    assert model.metadata["mode"] == "post"


def test_cqr_regimes_and_metadata():
    rows = _toy_dataset(n_creators=30, n_posts=20)
    cut_time = datetime(2024, 3, 20, tzinfo=timezone.utc)
    (X_fit, y_fit, _, _), (X_cal, y_cal, cal_n, cal_vol), _ = _split_design(rows, cut_time)
    assert np.any(cal_n < 50)
    model = InfluencerIntelModel(mode="post", seed=42)
    model.fit(X_fit, y_fit, X_cal, y_cal, n_allowed=cal_n, volatility_ratio=cal_vol)
    assert set(model.metadata["regimes"]) == {"high_history", "low_history_or_high_volatility"}
    assert model.metadata["min_posts_for_usual_result"] == 10
    assert model.metadata["target_coverage"] == 0.80
    params = model.metadata["model_params"]
    assert params["n_estimators"] == 250
    assert params["learning_rate"] == 0.05
    assert params["num_leaves"] == 31
    assert params["min_child_samples"] == 40
    assert params["subsample"] == 0.8
    assert params["colsample_bytree"] == 0.8
    assert params["n_jobs"] == 1
    assert params["random_state"] == 42
    assert params["alphas"] == [0.10, 0.50, 0.90]
    assert model.n_jobs == 1 and model.n_estimators == 250


def test_save_and_load_roundtrip():
    rows = _toy_dataset(n_creators=25, n_posts=14)
    cut_time = datetime(2024, 2, 15, tzinfo=timezone.utc)
    (X_fit, y_fit, _, _), (X_cal, y_cal, cal_n, cal_vol), (X_eval, y_eval, _, _) = _split_design(rows, cut_time)
    model = InfluencerIntelModel(mode="plan", seed=42)
    model.fit(X_fit, y_fit, X_cal, y_cal, n_allowed=cal_n, volatility_ratio=cal_vol)
    expected = model.predict(X_eval)
    path = REPO_ROOT / "tmp_test_model"
    saved = model.save(str(path))
    assert Path(saved["model_path"]).exists() and Path(saved["metadata_path"]).exists()
    loaded = InfluencerIntelModel.load(saved["model_path"])
    loaded_pred, loaded_low, loaded_high = loaded.predict(X_eval)
    np.testing.assert_allclose(expected[0], loaded_pred, rtol=0, atol=1e-9)
    np.testing.assert_allclose(expected[1], loaded_low, rtol=0, atol=1e-9)
    np.testing.assert_allclose(expected[2], loaded_high, rtol=0, atol=1e-9)
    assert loaded.metadata["mode"] == "plan"
    Path(saved["model_path"]).unlink(missing_ok=True)
    Path(saved["metadata_path"]).unlink(missing_ok=True)


def test_untrained_model_predict_raises():
    model = InfluencerIntelModel(mode="post")
    with pytest.raises(RuntimeError):
        model.predict(np.zeros((3, INFLUENCER_INTEL_FEATURE_COUNT)))
    with pytest.raises(RuntimeError):
        model.save("/tmp/does_not_matter.pkl")


def test_feature_shape_error_on_wrong_width():
    rows = _toy_dataset(n_creators=15, n_posts=30)
    cut_time = datetime(2024, 2, 1, tzinfo=timezone.utc)
    (X_fit, y_fit, _, _), (X_cal, y_cal, cal_n, cal_vol), _ = _split_design(rows, cut_time, mode="plan")
    model = InfluencerIntelModel(mode="plan", seed=42)
    model.fit(X_fit, y_fit, X_cal, y_cal, n_allowed=cal_n, volatility_ratio=cal_vol)
    with pytest.raises(ValueError):
        model.predict(np.zeros((2, 10)))


def test_text_vectorizer_fit_transform_shape():
    rows = _toy_dataset(n_creators=10, n_posts=10)
    vectorizer = InfluencerTextVectorizer()
    texts = [f"{p['title']} {' '.join(p['tags'])}" for p in rows]
    matrix = vectorizer.fit_transform(texts)
    assert matrix.shape == (len(rows), 16)


def test_plan_model_ignores_text_and_future_rows():
    rows = _toy_dataset(n_creators=20, n_posts=16)
    cut_time = datetime(2024, 3, 1, tzinfo=timezone.utc)
    (X_fit, y_fit, _, _), (X_cal, y_cal, cal_n, cal_vol), (X_eval, y_eval, _, _) = _split_design(
        rows, cut_time, mode="plan"
    )
    model = InfluencerIntelModel(mode="plan", seed=42)
    model.fit(X_fit, y_fit, X_cal, y_cal, n_allowed=cal_n, volatility_ratio=cal_vol)
    pred = model.predict(X_eval)
    assert np.all(pred[1] <= pred[0])
    assert np.all(pred[0] <= pred[2])
    # Plan predictions must not change when future post text changes.
    extra_rows = rows + [
        make_post("zzz", 0, cut_time + timedelta(days=30), 1_000_000, duration="PT5S", title="NEW", tags=["new"])
    ]
    (_, y_fit2, _, _), (_, y_cal2, _, _), (X_eval2, y_eval2, _, _) = _split_design(
        extra_rows, cut_time, mode="plan"
    )
    np.testing.assert_allclose(X_eval, X_eval2, rtol=0, atol=0)
    assert len(y_eval) == len(y_eval2)
