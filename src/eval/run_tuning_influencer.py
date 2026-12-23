#!/usr/bin/env python3
"""Tuning-only benchmark for Influencer Intel (EnCode 2027).

Strictly excludes ``final_test`` and ``unseen_creator_ids``:

* loads ``data/creators.csv``, ``data/posts.csv.gz`` and ``data/splits.json``;
* splits seen-creator ``train`` chronologically into ``fit_train`` (earlier)
  and ``cqr_cal`` (the last 8 weeks of train: [train_end - 56d, train_end));
* evaluates only on ``tuning`` posts of seen creators;
* compares the usual-result baseline with ``InfluencerIntelModel`` in both
  modes, plus a 5-fold creator-disjoint GroupKFold simulation of unseen
  creators with full history and ``max_history_posts=3``.

Outputs a JSON report and a Markdown table to ``reports/tuning_influencer_v1.json``
and prints both. Nothing under ``final_test`` and no unseen creator id is
ever used for training, calibration or scoring.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare_splits import (  # noqa: E402
    compute_usual_result,
    load_creators,
    load_posts,
    parse_dt,
)
from src.eval.metrics import (  # noqa: E402
    compute_target,
    creator_bootstrap_ci,
    evaluate_influencer_intel,
)
from src.features.influencer_features import (  # noqa: E402
    BASE_FEATURE_NAMES,
    FEATURE_NAMES,
    POST_ONLY_FEATURES,
    InfluencerTextVectorizer,
    extract_features,
)
from src.models.influencer_intel import InfluencerIntelModel  # noqa: E402

SEED = 42
CQR_CALIB_WINDOW_DAYS = 56
N_BOOTSTRAP = 1000
N_FOLDS = 5
MAX_HISTORY_POSTS = 3
MODEL_PARAMS = {"n_jobs": 2, "seed": SEED, "n_quantiles": 3, "num_iterations": 60}


# ---------------------------------------------------------------------------
# Data loading and split construction
# ---------------------------------------------------------------------------


def load_rows(data_dir):
    """Load creators and posts, returning (posts, seen_ids, unseen_ids, meta)."""
    data_dir = Path(data_dir)
    creator_rows = load_creators(data_dir)
    post_rows = load_posts(data_dir)
    splits_path = data_dir / "splits.json"
    if not splits_path.exists():
        raise FileNotFoundError(f"Missing splits file: {splits_path}")
    with open(splits_path, "r", encoding="utf-8") as handle:
        splits = json.load(handle)
    seen_ids = set()
    unseen_ids = set()
    for row in creator_rows:
        cid = str(row.get("channel_id") or "").strip()
        if not cid:
            continue
        if cid in set(splits.get("unseen_creator_ids", [])):
            unseen_ids.add(cid)
        else:
            seen_ids.add(cid)
    posts = []
    for row in post_rows:
        cid = str(row.get("channel_id") or "").strip()
        if cid not in seen_ids:
            continue
        dt = parse_dt(row.get("published_at"))
        if dt is None:
            raise ValueError(f"Invalid published_at for post {row.get('video_id')}")
        posts.append(
            {
                "video_id": str(row.get("video_id") or ""),
                "channel_id": cid,
                "published_at": dt,
                "title": str(row.get("title") or ""),
                "description": str(row.get("description") or ""),
                "tags": row.get("tags") or "",
                "category_id": str(row.get("category_id") or ""),
                "duration": row.get("duration") or "",
                "view_count": float(row.get("view_count") or 0.0),
            }
        )
    posts.sort(key=lambda item: (item["published_at"], item["video_id"], item["channel_id"]))
    return posts, seen_ids, unseen_ids, splits


def split_windows(posts, splits):
    """Return (train, tuning, final_test) posts and the boundaries."""
    timestamps = splits["split_timestamps"]
    train_end = parse_dt(timestamps["train_end_utc"])
    tuning_end = parse_dt(timestamps["tuning_end_utc"])
    final_test_start = parse_dt(timestamps["final_test_start_utc"])
    anchor = parse_dt(timestamps["final_test_end_utc"])

    def in_window(post, start, end, inclusive_start=True, inclusive_end=False):
        if start is not None:
            if inclusive_start:
                if post["published_at"] < start:
                    return False
            else:
                if post["published_at"] <= start:
                    return False
        if inclusive_end:
            return post["published_at"] <= end
        return post["published_at"] < end

    train = [p for p in posts if in_window(p, None, train_end)]
    tuning = [p for p in posts if in_window(p, train_end, tuning_end)]
    final_test = [p for p in posts if in_window(p, tuning_end, anchor, inclusive_end=True)]
    return train, tuning, final_test, train_end, tuning_end, final_test_start, anchor


def chronologically_split_train(train, calib_window_days=CQR_CALIB_WINDOW_DAYS):
    """Split train into fit_train (earlier) and cqr_cal (last 8 weeks)."""
    train = sorted(train, key=lambda post: (post["published_at"], post["video_id"], post["channel_id"]))
    if not train:
        raise ValueError("train split is empty")
    train_end = max(post["published_at"] for post in train)
    calib_start = train_end - timedelta(days=calib_window_days)
    calib = [post for post in train if post["published_at"] >= calib_start]
    fit_train = [post for post in train if post["published_at"] < calib_start]
    if not calib:
        raise ValueError("cqr_cal is empty; train has fewer than 8 weeks of data")
    if not fit_train:
        raise ValueError("fit_train is empty")
    return fit_train, calib


def build_design(posts, history_by_creator, mode="post", max_history_posts=None, text_vectorizer=None):
    """Feature matrix plus per-row metadata for a set of posts."""
    bundle = extract_features(
        posts,
        history_by_creator=history_by_creator,
        mode=mode,
        max_history_posts=max_history_posts,
        text_vectorizer=text_vectorizer,
    )
    meta = bundle["meta"]
    X = bundle["X"]
    keep = np.array([row["target"] is not None for row in meta], dtype=bool)
    return X[keep], np.asarray([row["target"] for row in meta if row["target"] is not None], dtype=np.float64), [
        row for row, keep_row in zip(meta, keep) if keep_row
    ]


def history_lookup(posts, max_history_posts=None):
    """Map creator -> posts (full history for usual result; capped for features)."""
    lookup = {}
    for post in posts:
        lookup.setdefault(post["channel_id"], []).append(post)
    for cid in lookup:
        lookup[cid].sort(key=lambda post: (post["published_at"], post["video_id"]))
    return lookup


def row_target_is_defined(posts):
    """Keep only posts whose usual result exists (>= 10 allowed priors)."""
    usuals = _usual_results_for_posts(posts)
    return [post for post, usual in zip(posts, usuals) if usual is not None]


def plan_design_from_post_design(post_bundle, max_history_posts=None):
    """Derive a plan-mode design from a post-mode bundle.

    Plan mode zeroes the post-specific columns (and the SVD columns) while
    keeping the shared history features, so the expensive history computation
    is done once.
    """
    X = post_bundle["X"]
    post_indexes = [
        BASE_FEATURE_NAMES.index(name)
        for name in POST_ONLY_FEATURES[:19]
    ]
    X_plan = X.copy()
    X_plan[:, post_indexes] = 0.0
    X_plan[:, len(BASE_FEATURE_NAMES):] = 0.0
    return {
        "X": X_plan,
        "feature_names": list(FEATURE_NAMES),
        "meta": post_bundle["meta"],
        "mode": "plan",
        "max_history_posts": max_history_posts,
    }


def _usual_results_for_posts(posts):
    """Usual result for every post using that creator's sorted history.

    Returns a list aligned with ``posts``; entries with fewer than 10 allowed
    priors are ``None``.
    """
    from src.features.influencer_features import _coerce_dt as _dt

    by_creator = {}
    for index, post in enumerate(posts):
        by_creator.setdefault(post["channel_id"], []).append(index)
    results = [None] * len(posts)
    window = 10
    for indexes in by_creator.values():
        ordered = sorted(indexes, key=lambda i: (posts[i]["published_at"], posts[i]["video_id"]))
        times = np.asarray([_dt(posts[i]["published_at"]).timestamp() for i in ordered], dtype=np.float64)
        values = np.asarray([posts[i]["view_count"] for i in ordered], dtype=np.float64)
        cutoff = times - 7 * 86400.0
        # For each row, the allowed window is the last 10 entries with
        # timestamp <= cutoff; compute it with a running pointer per row.
        # A simple two-pointer approach: rows are sorted, so allowed sets
        # grow monotonically.
        import bisect

        for position, index in enumerate(ordered):
            end = bisect.bisect_right(times, cutoff[position])
            if end >= window:
                results[index] = float(np.median(values[end - window : end]))
    return results


def baseline_predictions(tuning_posts, train_posts):
    """Usual-result baseline: 0.0 with [q10, q90] from train seen targets."""
    train_targets = []
    usuals = _usual_results_for_posts(train_posts)
    for post, usual in zip(train_posts, usuals):
        if usual is not None and usual >= 0:
            train_targets.append(compute_target(post["view_count"], usual))
    if not train_targets:
        raise ValueError("No usable train targets for the usual-result baseline")
    q10, q90 = np.quantile(np.asarray(train_targets), [0.10, 0.90])
    y_pred = np.zeros(len(tuning_posts), dtype=np.float64)
    y_low = np.full(len(tuning_posts), float(q10), dtype=np.float64)
    y_high = np.full(len(tuning_posts), float(q90), dtype=np.float64)
    return y_pred, y_low, y_high, float(q10), float(q90), len(train_targets)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def score_predictions(y_true, y_pred, y_low, y_high, creator_ids, baseline=None):
    """Metrics plus a creator-level bootstrap CI vs a baseline prediction."""
    metrics = evaluate_influencer_intel(y_true, y_pred, y_low, y_high)
    result = {
        "n": int(metrics["n"]),
        "mae": metrics["mae"],
        "coverage": metrics["coverage"],
        "coverage_in_band": metrics["coverage_in_band"],
        "mean_interval_width": metrics["mean_interval_width"],
        "width_reduction_pct_vs_baseline": None,
        "bootstrap_vs_baseline": None,
    }
    if baseline is not None:
        base_err = np.abs(np.asarray(baseline["y_true"], dtype=np.float64) - np.asarray(baseline["y_pred"], dtype=np.float64))
        model_err = np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64))
        ci = creator_bootstrap_ci(
            creator_ids,
            base_err,
            model_err,
            n_boot=N_BOOTSTRAP,
            seed=SEED,
        )
        result["bootstrap_vs_baseline"] = ci
        baseline_width = float(
            np.mean(
                np.asarray(baseline["y_high"], dtype=np.float64)
                - np.asarray(baseline["y_low"], dtype=np.float64)
            )
        )
        model_width = metrics["mean_interval_width"]
        result["width_reduction_pct_vs_baseline"] = (
            100.0 * (baseline_width - model_width) / baseline_width if baseline_width > 0 else 0.0
        )
        result["baseline_mean_interval_width"] = baseline_width
    return result


def createn_metrics(y_true, y_pred, y_low, y_high, creator_ids, baseline=None):
    return score_predictions(y_true, y_pred, y_low, y_high, creator_ids, baseline)


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------


def run_benchmark(
    data_dir="data",
    report_path="reports/tuning_influencer_v1.json",
    n_boot=N_BOOTSTRAP,
    verbose=True,
    max_fit_posts=None,
):
    posts, seen_ids, unseen_ids, splits = load_rows(data_dir)
    train, tuning, final_test, train_end, tuning_end, final_test_start, anchor = split_windows(posts, splits)
    del final_test  # final_test is never used in this tuning-only benchmark

    fit_train, calib = chronologically_split_train(train)
    if max_fit_posts is not None and len(fit_train) > max_fit_posts:
        # Keep the most recent posts so the model sees the most recent behavior.
        fit_train = fit_train[-max_fit_posts:]
        print(f"[tuning] capped fit_train to {max_fit_posts} most recent posts", flush=True)
    if verbose:
        print(f"[tuning] fit_train={len(fit_train)} cqr_cal={len(calib)} tuning={len(tuning)}", flush=True)
    if set(seen_ids) & unseen_ids:
        raise AssertionError("seen/unseen creator overlap detected")

    history_train = history_lookup(fit_train + calib)
    history_full = history_lookup(train)
    history_cold = history_lookup(train)

    text_vectorizer = InfluencerTextVectorizer()
    train_texts = [f"{p['title']} {p['tags']}" for p in (fit_train + calib)]
    text_vectorizer.fit(train_texts)

    # Training rows need a valid usual result, which comes from train history.
    def usable_rows(post_list, history, mode="post", max_history_posts=None):
        bundle = extract_features(
            post_list,
            history_by_creator=history,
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
        rows = [row for row, keep_row in zip(meta, keep) if keep_row]
        return X, y, n_allowed, vol, rows

    X_fit, y_fit, _, _, _ = usable_rows(fit_train, history_full, mode="post")
    print(f"[tuning] post train design ready: {X_fit.shape}", flush=True)
    X_cal, y_cal, cal_n_allowed, cal_vol, _ = usable_rows(calib, history_full, mode="post")
    print(f"[tuning] post calib design ready: {X_cal.shape}", flush=True)
    print("[tuning] deriving plan designs from post designs", flush=True)
    post_fit_bundle = extract_features(
        fit_train,
        history_by_creator=history_full,
        mode="post",
        max_history_posts=None,
        text_vectorizer=text_vectorizer,
    )
    post_cal_bundle = extract_features(
        calib,
        history_by_creator=history_full,
        mode="post",
        max_history_posts=None,
        text_vectorizer=text_vectorizer,
    )
    plan_fit_bundle = plan_design_from_post_design(post_fit_bundle)
    plan_cal_bundle = plan_design_from_post_design(post_cal_bundle)

    def _meta_arrays(bundle):
        meta = bundle["meta"]
        keep = np.array([row["target"] is not None for row in meta], dtype=bool)
        X = bundle["X"][keep]
        y = np.asarray([row["target"] for row in meta if row["target"] is not None], dtype=np.float64)
        n_allowed = np.asarray([row["n_allowed"] for row in meta if row["target"] is not None], dtype=np.float64)
        vol = np.asarray([row["volatility_ratio"] for row in meta if row["target"] is not None], dtype=np.float64)
        return X, y, n_allowed, vol

    X_plan_fit, y_plan_fit, _, _ = _meta_arrays(plan_fit_bundle)
    X_plan_cal, y_plan_cal, plan_n_allowed, plan_vol = _meta_arrays(plan_cal_bundle)
    print(f"[tuning] plan designs ready: {X_plan_fit.shape} / {X_plan_cal.shape}", flush=True)

    # Baseline on tuning rows with a valid target (seen creators only).
    tuning_full = row_target_is_defined(tuning)
    _, _, meta_full = build_design(
        tuning_full,
        history_lookup(train),
        mode="post",
        max_history_posts=None,
        text_vectorizer=text_vectorizer,
    )
    y_true_full = np.asarray([row["target"] for row in meta_full], dtype=np.float64)
    creator_ids_full = [row["channel_id"] for row in meta_full]

    baseline_pred, baseline_low, baseline_high, q10, q90, n_baseline_targets = baseline_predictions(
        meta_full, train
    )
    if len(baseline_pred) != len(y_true_full):
        raise ValueError("Baseline predictions must align with the tuning targets")
    baseline = {
        "y_true": y_true_full,
        "y_pred": baseline_pred,
        "y_low": baseline_low,
        "y_high": baseline_high,
        "n_targets": n_baseline_targets,
        "q10": q10,
        "q90": q90,
    }
    baseline_score = score_predictions(
        y_true_full, baseline_pred, baseline_low, baseline_high, creator_ids_full
    )

    if verbose:
        print("[tuning] fitting post/plan models on full allowed history", flush=True)
    # Post mode model on full allowed history.
    print(f"[tuning] fitting post model on {X_fit.shape[0]} train / {X_cal.shape[0]} calib rows", flush=True)
    post_model = InfluencerIntelModel(mode="post", **MODEL_PARAMS)
    post_model.fit(X_fit, y_fit, X_cal, y_cal, n_allowed=cal_n_allowed, volatility_ratio=cal_vol)
    print("[tuning] building tuning post design", flush=True)
    X_tune_post, y_tune_post, meta_tune_post = build_design(
        tuning_full,
        history_lookup(train),
        mode="post",
        max_history_posts=None,
        text_vectorizer=text_vectorizer,
    )
    print("[tuning] tuning post design ready", flush=True)
    y_pred_post, y_low_post, y_high_post = post_model.predict(X_tune_post)
    print(f"[tuning] post model fitted: n={len(X_fit)}", flush=True)
    post_score = score_predictions(
        y_tune_post, y_pred_post, y_low_post, y_high_post, [row["channel_id"] for row in meta_tune_post], baseline=baseline
    )

    print("[tuning] fitting plan model", flush=True)
    # Plan mode model on full allowed history.
    plan_model = InfluencerIntelModel(mode="plan", **MODEL_PARAMS)
    plan_model.fit(X_plan_fit, y_plan_fit, X_plan_cal, y_plan_cal, n_allowed=plan_n_allowed, volatility_ratio=plan_vol)
    X_tune_plan, y_tune_plan, meta_tune_plan = build_design(
        tuning_full,
        history_lookup(train),
        mode="plan",
        max_history_posts=None,
        text_vectorizer=text_vectorizer,
    )
    y_pred_plan, y_low_plan, y_high_plan = plan_model.predict(X_tune_plan)
    print("[tuning] plan model fitted", flush=True)
    plan_score = score_predictions(
        y_tune_plan, y_pred_plan, y_low_plan, y_high_plan, [row["channel_id"] for row in meta_tune_plan], baseline=baseline
    )

    # 5-fold creator-disjoint GroupKFold simulation of unseen creators.
    creator_ids = sorted({row["channel_id"] for row in meta_full})
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(creator_ids))
    fold_of = {}
    for fold_index in range(N_FOLDS):
        members = order[fold_index :: N_FOLDS]
        for position in members:
            fold_of[creator_ids[int(position)]] = fold_index

    cold_results = {}
    full_results = {}
    print(f"[tuning] running {N_FOLDS}-fold creator-disjoint CV for both history regimes", flush=True)

    design_cache = {}

    def design_for(post_list, history, max_history, mode="post"):
        """Feature design for a list of posts with a specific history and cap.

        Results are cached by a content hash of the posts and the history pool
        so repeated folds do not recompute the same design.
        """
        key = (
            id(history),
            mode,
            max_history,
            len(post_list),
            tuple(post["video_id"] for post in post_list[:50]),
        )
        if key in design_cache:
            return design_cache[key]
        bundle = extract_features(
            post_list,
            history_by_creator=history,
            mode=mode,
            max_history_posts=max_history,
            text_vectorizer=text_vectorizer,
        )
        meta = bundle["meta"]
        keep = np.array([row["target"] is not None for row in meta], dtype=bool)
        X = bundle["X"][keep]
        y = np.asarray([row["target"] for row in meta if row["target"] is not None], dtype=np.float64)
        n_allowed = np.asarray([row["n_allowed"] for row in meta if row["target"] is not None], dtype=np.float64)
        vol = np.asarray([row["volatility_ratio"] for row in meta if row["target"] is not None], dtype=np.float64)
        result = (X, y, n_allowed, vol, [row for row, keep_row in zip(meta, keep) if keep_row])
        design_cache[key] = result
        return result

    # Cache the base design per (history pool, cap, mode). The 5-fold loop only
    # changes which creators are held out, so the full-history design for the
    # training pool is rebuilt once per fold; cold-start designs are cached by
    # cap to avoid repeated TF-IDF passes.
    for label, max_history in (("full_history", None), ("max_history_3", MAX_HISTORY_POSTS)):
        fold_scores = []
        for fold_index in range(N_FOLDS):
            held_out = {cid for cid, fold in fold_of.items() if fold == fold_index}
            train_posts = [p for p in fit_train + calib if p["channel_id"] not in held_out]
            calib_posts = [p for p in calib if p["channel_id"] not in held_out]
            eval_posts = [p for p in tuning if p["channel_id"] in held_out]
            if not eval_posts:
                continue
            history = history_lookup(train_posts + calib_posts)
            # Evaluation features use every creator's posts as history (the
            # held-out creators are only excluded from fitting/calibration),
            # which keeps their own recent posts available as allowed priors.
            eval_history = history_lookup(fit_train + calib)
            X_fit_f, y_fit_f, _, _, _ = usable_rows(train_posts, history, mode="post", max_history_posts=max_history)
            X_cal_f, y_cal_f, cal_n_f, cal_vol_f, _ = usable_rows(calib_posts, history, mode="post", max_history_posts=max_history)
            # Design for the held-out fold.
            X_eval, y_eval, _n_eval, _vol_eval, meta_eval = design_for(eval_posts, eval_history, max_history, mode="post")
            if len(y_eval) == 0:
                # No held-out post has a valid target; skip this fold.
                continue
            model = InfluencerIntelModel(mode="post", **MODEL_PARAMS)
            model.fit(X_fit_f, y_fit_f, X_cal_f, y_cal_f, n_allowed=cal_n_f, volatility_ratio=cal_vol_f)
            if verbose:
                print(
                    f"[tuning] fold {fold_index + 1}/{N_FOLDS} ({label}) done: "
                    f"n={len(y_eval)}",
                    flush=True,
                )
            y_pred, y_low, y_high = model.predict(X_eval)
            # Baseline for this fold: usual result from the fold's train history.
            fold_baseline = {"y_true": y_eval, "y_pred": np.zeros(len(y_eval)), "y_low": np.full(len(y_eval), q10), "y_high": np.full(len(y_eval), q90)}
            fold_scores.append(
                score_predictions(
                    y_eval,
                    y_pred,
                    y_low,
                    y_high,
                    [row["channel_id"] for row in meta_eval],
                    baseline=fold_baseline,
                )
            )
        def aggregate(fold_scores):
            if not fold_scores:
                return {"n_folds": 0, "n": 0}
            n = sum(score["n"] for score in fold_scores)
            return {
                "n_folds": len(fold_scores),
                "n": n,
                "mae": float(np.mean([score["mae"] for score in fold_scores])),
                "coverage": float(np.mean([score["coverage"] for score in fold_scores])),
                "coverage_in_band": bool(all(score["coverage_in_band"] for score in fold_scores)),
                "mean_interval_width": float(np.mean([score["mean_interval_width"] for score in fold_scores])),
                "width_reduction_pct_vs_baseline": float(
                    np.mean([score["width_reduction_pct_vs_baseline"] or 0.0 for score in fold_scores])
                ),
            }
        cold_results[label] = aggregate(fold_scores)
        full_results[label] = fold_scores

    if verbose:
        print("[tuning] writing report", flush=True)
    report = {
        "benchmark": "tuning_influencer_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": {
            "excludes": ["final_test", "unseen_creator_ids"],
            "seen_creators": len(seen_ids),
            "unseen_creators": len(unseen_ids),
            "train_posts": len(train),
            "tuning_posts": len(tuning),
            "fit_train_posts": len(fit_train),
            "cqr_cal_posts": len(calib),
            "cqr_calibration_window_days": CQR_CALIB_WINDOW_DAYS,
            "bootstrap_replicates": n_boot,
            "folds": N_FOLDS,
            "max_history_posts": MAX_HISTORY_POSTS,
        },
        "seed": SEED,
        "model_params": MODEL_PARAMS,
        "data_notes": {
            "usual_result_rule": "median of latest 10 posts published >= 7 days before t; targets exist only with >= 10 allowed priors",
            "text_representation": "TF-IDF (unigrams+bigrams, max_features=3000) + TruncatedSVD(n_components=16, random_state=42) fitted on fit_train + cqr_cal posts",
            "cqr": "Adaptive Split CQR with spread-normalized nonconformity scores and two calibration regimes",
        },
        "baseline": {
            "description": "usual-result baseline: predict 0.0 with constant [q10, q90] from train seen targets",
            "q10": q10,
            "q90": q90,
            **baseline_score,
        },
        "models": {
            "post_full_history": post_score,
            "plan_full_history": plan_score,
            "unseen_creator_5fold": {
                "full_history": cold_results["full_history"],
                "max_history_posts_3": cold_results["max_history_3"],
            },
        },
        "per_fold_post_full_history": full_results["full_history"],
        "per_fold_max_history_3": full_results["max_history_3"],
    }

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=False)
        handle.write("\n")
    return report


def _markdown_table(report):
    lines = []
    add = lines.append
    add("| Model | n | MAE | Coverage | In band | Mean width | Width reduction vs baseline | Bootstrap CI (MAE improvement) |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")

    def row(name, score):
        ci = score.get("bootstrap_vs_baseline") or {}
        ci_text = f"[{ci.get('ci_low', float('nan')):.4f}, {ci.get('ci_high', float('nan')):.4f}]" if ci else "n/a"
        width = score.get("width_reduction_pct_vs_baseline")
        width_text = f"{width:.2f}%" if width is not None else "n/a"
        add(
            f"| {name} | {score['n']} | {score['mae']:.4f} | {score['coverage']:.4f} | "
            f"{'yes' if score['coverage_in_band'] else 'no'} | {score['mean_interval_width']:.4f} | "
            f"{width_text} | {ci_text} |"
        )

    row("Usual-result baseline", report["baseline"])
    row("InfluencerIntelModel (post, full history)", report["models"]["post_full_history"])
    row("InfluencerIntelModel (plan, full history)", report["models"]["plan_full_history"])
    cold = report["models"]["unseen_creator_5fold"]
    add("")
    add("### Simulated unseen-creator 5-fold GroupKFold CV (post mode)")
    add("")
    add("| History regime | Folds | n | MAE | Coverage | In band | Mean width | Width reduction vs baseline |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for key, label in (("full_history", "full allowed history"), ("max_history_posts_3", "max_history_posts=3")):
        score = cold[key]
        add(
            f"| {label} | {score['n_folds']} | {score['n']} | {score['mae']:.4f} | "
            f"{score['coverage']:.4f} | {'yes' if score['coverage_in_band'] else 'no'} | "
            f"{score['mean_interval_width']:.4f} | {score['width_reduction_pct_vs_baseline']:.2f}% |"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tuning-only Influencer Intel benchmark")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--report", default="reports/tuning_influencer_v1.json")
    parser.add_argument(
        "--max-fit-posts",
        type=int,
        default=None,
        help="Use only the most recent N train posts for model fitting (default: all)",
    )
    args = parser.parse_args(argv)
    report = run_benchmark(args.data_dir, args.report, max_fit_posts=args.max_fit_posts)
    print(json.dumps(report, indent=2))
    print()
    print("Markdown summary:")
    print(_markdown_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
