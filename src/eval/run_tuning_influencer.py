#!/usr/bin/env python3
"""Tuning-only benchmark v2 for Influencer Intel (EnCode 2027).

Strictly tuning-only: ``final_test`` rows are never loaded or scored, and
unseen creators (``unseen_creator_ids``) are excluded from the post pool.

Workflow:
* seen-creator ``train`` is split into ``fit_train`` and ``cqr_cal`` (the
  last 8 weeks of train: ``[train_end - 56d, train_end)``);
* models train on 100% of eligible seen-creator ``fit_train`` posts and
  calibrate CQR on 100% of eligible seen-creator ``cqr_cal`` posts (eligible
  means at least 10 allowed priors ``<= t - 7d``); no training-row cap;
* all five models are scored on the exact same eligible seen-creator
  ``tuning`` rows:
    1. usual-result baseline (intervals from seen train targets),
    2. ``InfluencerIntelModel(mode="post")`` - full history,
    3. ``InfluencerIntelModel(mode="plan")`` - full history,
    4. 5-fold creator GroupKFold CV (post mode, full history),
    5. 5-fold creator GroupKFold CV (post mode, ``max_history_posts=3``);
* each score reports ``n``, ``mae``, ``coverage``, ``coverage_in_band``,
  ``mean_width``, ``width_reduction_pct`` and a 1,000x creator-bootstrap CI
  (``mean_improvement``, ``ci_low``, ``ci_high``, ``clear_win``) against the
  baseline on the same rows.

Writes ``reports/tuning_influencer_v2.json`` by default.
"""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare_splits import load_creators, load_posts, parse_dt  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    compute_target,
    creator_bootstrap_ci,
    evaluate_influencer_intel,
)
from src.features.influencer_features import (  # noqa: E402
    InfluencerTextVectorizer,
    assemble_features,
    build_history_index,
    build_texts,
    extract_base_features,
)
from src.models.influencer_intel import InfluencerIntelModel  # noqa: E402

SEED = 42
CQR_CALIB_WINDOW_DAYS = 56
N_BOOTSTRAP = 1000
N_FOLDS = 5
MAX_HISTORY_POSTS = 3
TARGET_MIN_PRIOR_POSTS = 10
MODEL_PARAMS = {"n_jobs": 1, "seed": SEED, "n_quantiles": 3}


# ---------------------------------------------------------------------------
# Data loading and split construction
# ---------------------------------------------------------------------------


def load_seen_posts(data_dir):
    """Load seen-creator posts, seen creator ids, unseen count and splits."""
    data_dir = Path(data_dir)
    creator_rows = load_creators(data_dir)
    post_rows = load_posts(data_dir)
    splits_path = data_dir / "splits.json"
    if not splits_path.exists():
        raise FileNotFoundError(f"Missing splits file: {splits_path}")
    with open(splits_path, "r", encoding="utf-8") as handle:
        splits = json.load(handle)

    unseen = {str(cid).strip() for cid in splits.get("unseen_creator_ids", [])}
    seen_ids = set()
    for row in creator_rows:
        cid = str(row.get("channel_id") or "").strip()
        if cid and cid not in unseen:
            seen_ids.add(cid)

    posts = []
    seen_posts = 0
    for row in post_rows:
        cid = str(row.get("channel_id") or "").strip()
        if cid not in seen_ids:
            continue
        seen_posts += 1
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
    return posts, seen_ids, len(unseen), splits


def split_train_tuning(posts, splits):
    """Return seen-creator ``(train, tuning, train_end)``; final_test is ignored."""
    timestamps = splits["split_timestamps"]
    train_end = parse_dt(timestamps["train_end_utc"])
    tuning_end = parse_dt(timestamps["tuning_end_utc"])
    if train_end is None or tuning_end is None:
        raise ValueError("splits.json is missing train/tuning timestamps")
    train = [post for post in posts if post["published_at"] < train_end]
    tuning = [post for post in posts if train_end <= post["published_at"] < tuning_end]
    return train, tuning, train_end


def chronologically_split_train(train, train_end, calib_window_days=CQR_CALIB_WINDOW_DAYS):
    """Split train into fit_train (earlier) and cqr_cal (last 8 weeks)."""
    calib_start = train_end - timedelta(days=calib_window_days)
    calib = [post for post in train if post["published_at"] >= calib_start]
    fit_train = [post for post in train if post["published_at"] < calib_start]
    if not fit_train:
        raise ValueError("fit_train is empty")
    if not calib:
        raise ValueError("cqr_cal is empty; train has fewer than 8 weeks of data")
    return fit_train, calib


# ---------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------


def _arrays_from_bundle(bundle, meta):
    return {
        "X": np.asarray(bundle["X"], dtype=np.float64),
        "y": np.asarray([row["target"] for row in meta], dtype=np.float64),
        "n_allowed": np.asarray([row["n_allowed"] for row in meta], dtype=np.float64),
        "volatility_ratio": np.asarray(
            [row["volatility_ratio"] for row in meta], dtype=np.float64
        ),
        "meta": meta,
    }


def build_designs(
    posts,
    history_index,
    text_vectorizer,
    caps=(None, MAX_HISTORY_POSTS),
    include_plan=False,
):
    """Build eligible-row designs for each history cap on one post set.

    Eligibility is ``meta["target"] is not None`` (>= 10 allowed priors
    ``<= t - 7d``). The post-specific columns are built once per cap and plan
    designs are derived by zeroing them (``assemble_features``).
    """
    texts_all = build_texts(posts)
    designs = {}
    for cap in caps:
        base = extract_base_features(
            posts,
            mode="post",
            max_history_posts=cap,
            history_index=history_index,
        )
        meta_all = base["meta"]
        keep = np.asarray([row["target"] is not None for row in meta_all], dtype=bool)
        meta = [row for row, flag in zip(meta_all, keep) if flag]
        base_x = np.asarray(base["X"], dtype=np.float64)[keep]
        base_filtered = {
            "X": base_x,
            "feature_names": base["feature_names"],
            "meta": meta,
            "mode": "post",
            "max_history_posts": cap,
        }
        texts_kept = [text for text, flag in zip(texts_all, keep) if flag]
        text_svd = (
            text_vectorizer.transform(texts_kept)
            if text_vectorizer is not None
            else None
        )
        post_bundle = assemble_features(base_filtered, text_svd=text_svd, mode="post")
        designs[cap] = {"post": _arrays_from_bundle(post_bundle, meta)}
        if include_plan and cap is None:
            plan_bundle = assemble_features(base_filtered, text_svd=None, mode="plan")
            designs[cap]["plan"] = _arrays_from_bundle(plan_bundle, meta)
    return designs


def baseline_predictions(tuning_size, fit_design, cal_design):
    """Usual-result baseline: 0.0 with [q10, q90] from seen train targets."""
    train_targets = np.concatenate([fit_design["y"], cal_design["y"]])
    if train_targets.size == 0:
        raise ValueError("No usable train targets for the usual-result baseline")
    q10, q90 = np.quantile(train_targets, [0.10, 0.90])
    y_pred = np.zeros(tuning_size, dtype=np.float64)
    y_low = np.full(tuning_size, float(q10), dtype=np.float64)
    y_high = np.full(tuning_size, float(q90), dtype=np.float64)
    return y_pred, y_low, y_high, float(q10), float(q90), int(train_targets.size)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_predictions(y_true, y_pred, y_low, y_high, creator_ids, baseline=None):
    """Metrics plus width reduction and creator-bootstrap CI vs baseline."""
    metrics = evaluate_influencer_intel(y_true, y_pred, y_low, y_high)
    result = {
        "n": int(metrics["n"]),
        "mae": float(metrics["mae"]),
        "coverage": float(metrics["coverage"]),
        "coverage_in_band": bool(metrics["coverage_in_band"]),
        "mean_width": float(metrics["mean_interval_width"]),
        "width_reduction_pct": None,
        "creator_bootstrap_ci": None,
    }
    if baseline is not None:
        y_true = np.asarray(y_true, dtype=np.float64)
        base_err = np.abs(y_true - np.asarray(baseline["y_pred"], dtype=np.float64))
        model_err = np.abs(y_true - np.asarray(y_pred, dtype=np.float64))
        result["creator_bootstrap_ci"] = creator_bootstrap_ci(
            creator_ids,
            base_err,
            model_err,
            n_boot=N_BOOTSTRAP,
            seed=SEED,
        )
        baseline_width = float(
            np.mean(
                np.asarray(baseline["y_high"], dtype=np.float64)
                - np.asarray(baseline["y_low"], dtype=np.float64)
            )
        )
        result["width_reduction_pct"] = (
            100.0 * (baseline_width - result["mean_width"]) / baseline_width
            if baseline_width > 0
            else 0.0
        )
    return result


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------


def _fit_and_predict(mode, fit_design, cal_design, eval_design):
    model = InfluencerIntelModel(mode=mode, **MODEL_PARAMS)
    model.fit(
        fit_design["X"],
        fit_design["y"],
        cal_design["X"],
        cal_design["y"],
        n_allowed=cal_design["n_allowed"],
        volatility_ratio=cal_design["volatility_ratio"],
    )
    y_pred, y_low, y_high = model.predict(
        eval_design["X"],
        n_allowed=eval_design["n_allowed"],
        volatility_ratio=eval_design["volatility_ratio"],
    )
    return y_pred, y_low, y_high, model


def _group_folds(creator_ids, n_folds=N_FOLDS):
    """Deterministic creator-disjoint GroupKFold assignment."""
    creators = sorted(set(creator_ids))
    if len(creators) < n_folds:
        raise ValueError(f"Need at least {n_folds} creators for GroupKFold, got {len(creators)}")
    folds = {}
    gkf = GroupKFold(n_splits=n_folds)
    placeholder = np.zeros(len(creators), dtype=np.float64)
    for fold_index, (_, test_idx) in enumerate(
        gkf.split(placeholder, groups=np.asarray(creators, dtype=object))
    ):
        for position in test_idx:
            folds[creators[int(position)]] = fold_index
    return folds


def _cross_validated_predictions(fit_design, cal_design, eval_design, fold_of, n_folds=N_FOLDS):
    """Pool out-of-fold predictions; every eval row is predicted exactly once."""
    fit_meta = fit_design["meta"]
    cal_meta = cal_design["meta"]
    eval_creators = [row["channel_id"] for row in eval_design["meta"]]
    n_eval = len(eval_creators)
    y_pred = np.zeros(n_eval, dtype=np.float64)
    y_low = np.zeros(n_eval, dtype=np.float64)
    y_high = np.zeros(n_eval, dtype=np.float64)
    predicted = np.zeros(n_eval, dtype=bool)

    for fold_index in range(n_folds):
        held_out = {cid for cid, fold in fold_of.items() if fold == fold_index}
        eval_mask = np.asarray([cid in held_out for cid in eval_creators], dtype=bool)
        if not eval_mask.any():
            continue
        fit_mask = np.asarray(
            [row["channel_id"] not in held_out for row in fit_meta], dtype=bool
        )
        cal_mask = np.asarray(
            [row["channel_id"] not in held_out for row in cal_meta], dtype=bool
        )
        if not fit_mask.any() or not cal_mask.any():
            raise ValueError(f"Fold {fold_index} has no training or calibration rows")
        model = InfluencerIntelModel(mode="post", **MODEL_PARAMS)
        model.fit(
            fit_design["X"][fit_mask],
            fit_design["y"][fit_mask],
            cal_design["X"][cal_mask],
            cal_design["y"][cal_mask],
            n_allowed=cal_design["n_allowed"][cal_mask],
            volatility_ratio=cal_design["volatility_ratio"][cal_mask],
        )
        fold_pred, fold_low, fold_high = model.predict(
            eval_design["X"][eval_mask],
            n_allowed=eval_design["n_allowed"][eval_mask],
            volatility_ratio=eval_design["volatility_ratio"][eval_mask],
        )
        y_pred[eval_mask] = fold_pred
        y_low[eval_mask] = fold_low
        y_high[eval_mask] = fold_high
        predicted[eval_mask] = True

    if not predicted.all():
        raise RuntimeError("Every tuning row must be predicted by exactly one fold")
    return y_pred, y_low, y_high


def run_benchmark(
    data_dir="data",
    report_path="reports/tuning_influencer_v2.json",
    verbose=True,
):
    posts, seen_ids, unseen_count, splits = load_seen_posts(data_dir)
    train, tuning, train_end = split_train_tuning(posts, splits)
    fit_train, calib = chronologically_split_train(train, train_end)
    if verbose:
        print(
            f"[tuning] seen posts={len(posts)} fit_train={len(fit_train)} "
            f"cqr_cal={len(calib)} tuning={len(tuning)}",
            flush=True,
        )

    history_index = build_history_index(history_by_creator=_group_posts(train))
    text_vectorizer = InfluencerTextVectorizer()
    text_vectorizer.fit(build_texts(fit_train + calib))

    fit_designs = build_designs(
        fit_train, history_index, text_vectorizer, include_plan=True
    )
    cal_designs = build_designs(
        calib, history_index, text_vectorizer, include_plan=True
    )
    tune_designs = build_designs(
        tuning, history_index, text_vectorizer, include_plan=True
    )

    fit_full = fit_designs[None]["post"]
    cal_full = cal_designs[None]["post"]
    tune_full = tune_designs[None]["post"]
    tune_plan = tune_designs[None]["plan"]
    tune_cold = tune_designs[MAX_HISTORY_POSTS]["post"]
    fit_cold = fit_designs[MAX_HISTORY_POSTS]["post"]
    cal_cold = cal_designs[MAX_HISTORY_POSTS]["post"]

    y_true = tune_full["y"]
    creator_ids = [row["channel_id"] for row in tune_full["meta"]]
    if verbose:
        print(
            f"[tuning] eligible fit_train={fit_full['y'].size} "
            f"cqr_cal={cal_full['y'].size} tuning={y_true.size}",
            flush=True,
        )

    base_pred, base_low, base_high, q10, q90, n_train_targets = baseline_predictions(
        y_true.size, fit_full, cal_full
    )
    baseline = {"y_pred": base_pred, "y_low": base_low, "y_high": base_high}
    baseline_score = score_predictions(
        y_true, base_pred, base_low, base_high, creator_ids, baseline=None
    )
    baseline_score.update({"q10": q10, "q90": q90, "n_train_targets": n_train_targets})

    if verbose:
        print("[tuning] fitting post model (full history)", flush=True)
    post_pred, post_low, post_high, post_model = _fit_and_predict(
        "post", fit_full, cal_full, tune_full
    )
    post_score = score_predictions(
        y_true, post_pred, post_low, post_high, creator_ids, baseline=baseline
    )

    if verbose:
        print("[tuning] fitting plan model (full history)", flush=True)
    plan_pred, plan_low, plan_high, plan_model = _fit_and_predict(
        "plan", fit_designs[None]["plan"], cal_designs[None]["plan"], tune_plan
    )
    plan_score = score_predictions(
        y_true, plan_pred, plan_low, plan_high, creator_ids, baseline=baseline
    )

    fold_of = _group_folds(list(seen_ids))
    cv_scores = {}
    for label, fit_design, cal_design, eval_design in (
        ("unseen_creator_5fold_full_history", fit_full, cal_full, tune_full),
        (
            "unseen_creator_5fold_max_history_posts_3",
            fit_cold,
            cal_cold,
            tune_cold,
        ),
    ):
        if verbose:
            print(f"[tuning] running 5-fold GroupKFold CV: {label}", flush=True)
        cv_pred, cv_low, cv_high = _cross_validated_predictions(
            fit_design, cal_design, eval_design, fold_of
        )
        cv_scores[label] = score_predictions(
            y_true, cv_pred, cv_low, cv_high, creator_ids, baseline=baseline
        )

    model_params = post_model.metadata.get("model_params", dict(MODEL_PARAMS))
    report = {
        "benchmark": "tuning_influencer_v2",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": {
            "excludes": ["final_test", "unseen_creator_ids"],
            "seen_creators": len(seen_ids),
            "unseen_creators": unseen_count,
            "train_posts": len(train),
            "tuning_posts": len(tuning),
            "fit_train_posts": len(fit_train),
            "cqr_cal_posts": len(calib),
            "eligible_fit_train_posts": int(fit_full["y"].size),
            "eligible_cqr_cal_posts": int(cal_full["y"].size),
            "eligible_tuning_posts": int(y_true.size),
            "eligible_tuning_creators": len(set(creator_ids)),
            "training_row_cap": None,
            "cqr_calibration_window_days": CQR_CALIB_WINDOW_DAYS,
            "bootstrap_replicates": N_BOOTSTRAP,
            "folds": N_FOLDS,
            "max_history_posts": MAX_HISTORY_POSTS,
        },
        "seed": SEED,
        "model_params": model_params,
        "tuning_set": {
            "rule": "seen tuning posts with >= 10 allowed priors <= t - 7d",
            "n": int(y_true.size),
            "n_creators": len(set(creator_ids)),
            "min_prior_posts": TARGET_MIN_PRIOR_POSTS,
            "prior_same_set_for_all_models": True,
        },
        "baseline": baseline_score,
        "models": {
            "post_full_history": post_score,
            "plan_full_history": plan_score,
            **cv_scores,
        },
        "data_notes": {
            "usual_result_rule": "median of latest 10 posts published >= 7 days before t; targets exist only with >= 10 allowed priors",
            "text_representation": "TF-IDF (unigrams+bigrams, max_features=3000) + TruncatedSVD(n_components=16, random_state=42) fitted on fit_train + cqr_cal posts",
            "cqr": "Adaptive Split CQR on direct residual quantiles with two regimes (high_history vs low_history_or_high_volatility)",
        },
    }

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=False)
        handle.write("\n")
    return report


def _group_posts(posts):
    grouped = {}
    for post in posts:
        grouped.setdefault(post["channel_id"], []).append(post)
    return grouped


def _markdown_table(report):
    lines = []
    add = lines.append
    add(
        "| Model | n | MAE | Coverage | In band | Mean width | "
        "Width reduction vs baseline | Bootstrap CI (MAE improvement) |"
    )
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")

    def row(name, score):
        ci = score.get("creator_bootstrap_ci") or {}
        if ci:
            ci_text = (
                f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] "
                f"(clear_win={ci['clear_win']})"
            )
        else:
            ci_text = "n/a"
        width = score.get("width_reduction_pct")
        width_text = f"{width:.2f}%" if width is not None else "n/a"
        add(
            f"| {name} | {score['n']} | {score['mae']:.4f} | "
            f"{score['coverage']:.4f} | {'yes' if score['coverage_in_band'] else 'no'} | "
            f"{score['mean_width']:.4f} | {width_text} | {ci_text} |"
        )

    row("Usual-result baseline", report["baseline"])
    row("InfluencerIntelModel (post, full history)", report["models"]["post_full_history"])
    row("InfluencerIntelModel (plan, full history)", report["models"]["plan_full_history"])
    row(
        "Unseen-creator 5-fold GroupKFold (post, full history)",
        report["models"]["unseen_creator_5fold_full_history"],
    )
    row(
        "Unseen-creator 5-fold GroupKFold (post, max_history_posts=3)",
        report["models"]["unseen_creator_5fold_max_history_posts_3"],
    )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tuning-only Influencer Intel benchmark v2")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--report", default="reports/tuning_influencer_v2.json")
    args = parser.parse_args(argv)
    report = run_benchmark(args.data_dir, args.report)
    print(json.dumps(report, indent=2))
    print()
    print("Markdown summary:")
    print(_markdown_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
