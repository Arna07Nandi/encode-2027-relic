#!/usr/bin/env python3
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare_splits import load_creators
from src.eval.influencer_slice_metrics import compute_slice_metrics
from src.eval.run_tuning_influencer import (
    MAX_HISTORY_POSTS,
    MODEL_PARAMS,
    N_BOOTSTRAP,
    N_FOLDR,
    SEED,
    baseline_predictions,
    build_designs,
    chronologically_split_train,
    load_seen_posts,
    score_predictions,
    split_train_tuning,
    _cross_validated_predictions,
    _fit_and_predict,
    _group_folds,
)
from src.features.influencer_features import (
    InfluencerTextVectorizer,
    build_history_index,
    build_texts,
)
from src.models.influencer_dropout import build_history_dropout_design

def _creator_info(data_dir):
    info = {}
    for row in load_creators(data_dir):
        cid = str(row.get("channel_id") or "").strip()
        if not cid:
            continue
        info[cid] = {
            "domain": str(row.get("domain") or "unknown").strip() or "unknown",
            "subscriber_band": str(row.get("subscriber_band") or "").strip()
            or "unknown",
        }
    return info


def run_benchmark(data_dir="data", report_path="reports/tuning_influencer_v3.json"):
    posts, seen_ids, unseen_count, splits = load_seen_posts(data_dir)
    train, tuning, train_end = split_train_tuning(posts, splits)
    fit_train, calib = chronologically_split_train(train, train_end)

    history_index = build_history_index(history_by_creator=_group_posts(train))
    text_vectorizer = InfluencerTextVectorizer()
    text_vectorizer.fit(build_texts(fit_train + calib))

    fit_designs = build_designs(fit_train, history_index, text_vectorizer, include_plan=True)
    cal_designs = build_designs(calib, history_index, text_vectorizer, include_plan=True)
    tune_designs = build_designs(tuning, history_index, text_vectorizer, include_plan=True)

    fit_full = fit_designs[None]["post"]
    cal_full = cal_designs[None]["post"]
    tune_full = tune_designs[None]["post"]
    tune_cold = tune_designs[MAX_HISTORY_POSTS]["post"]
    fit_cold = fit_designs[MAX_HISTORY_POSTS]["post"]
    cal_cold = cal_designs[MAX_HISTORY_POSTS]["post"]

    y_true = tune_full["y"]
    creator_ids = [row["channel_id"] for row in tune_full["meta"]]

    base_pred, base_low, base_high, q10, q90, n_train_targets = baseline_predictions(
        y_true.size, fit_full, cal_full
    )
    baseline = {"y_pred": base_pred, "y_low": base_low, "y_high": base_high}
    baseline_score = score_predictions(
        y_true, base_pred, base_low, base_high, creator_ids, baseline=None
    )
    baseline_score.update({"q10": float(q10), "q90": float(q90), "n_train_targets": int(n_train_targets)})

    # History-dropout augmented post model.
    dropout = build_history_dropout_design(
        fit_train,
        history_index,
        text_vectorizer,
        cqr_cal=calib,
        seed=SEED,
        dropout_ratio=0.30,
        cal_dropout_ratio=0.25,
    )
    post_pred, post_low, post_high, _ = _fit_and_predict(
        "post",
        {
            "X": dropout["X"],
            "y": dropout["y"],
            "meta": dropout["meta"],
            "n_allowed": dropout["n_allowed"],
            "volatility_ratio": dropout["volatility_ratio"],
        },
        {
            "X": dropout["cal_X"],
            "y": dropout["cal_y"],
            "meta": dropout["cal_meta"],
            "n_allowed": dropout["cal_n_allowed"],
            "volatility_ratio": dropout["cal_volatility_ratio"],
        },
        tune_full,
    )
    # _fit_and_predict expects design dicts with X,y,n_allowed,volatility_ratio keys.
    post_score = score_predictions(
        y_true, post_pred, post_low, post_high, creator_ids, baseline=baseline
    )

    fold_of = _group_folds(list(seen_ids))
    cv_full_pred, cv_full_low, cv_full_high = _cross_validated_predictions(
        fit_full, cal_full, tune_full, fold_of
    )
    cv_full_score = score_predictions(
        y_true, cv_full_pred, cv_full_low, cv_full_high, creator_ids, baseline=baseline
    )

    cv_cold_pred, cv_cold_low, cv_cold_high = _cross_validated_predictions(
        fit_cold, cal_cold, tune_cold, fold_of
    )
    cv_cold_score = score_predictions(
        y_true, cv_cold_pred, cv_cold_low, cv_cold_high, creator_ids, baseline=baseline
    )

    creator_info = _creator_info(data_dir)
    slice_post = compute_slice_metrics(
        tune_full["meta"], y_true, post_pred, post_low, post_high, creator_info=creator_info
    )
    slice_cold = compute_slice_metrics(
        tune_cold["meta"], y_true, cv_cold_pred, cv_cold_low, cv_cold_high, creator_info=creator_info
    )

    report = {
        "benchmark": "tuning_influencer_v3",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": {
            "excludes": ["final_test", "unseen_creator_ids"],
            "seen_creators": len(seen_ids),
            "unseen_creators": unseen_count,
            "eligible_tuning_posts": int(y_true.size),
            "eligible_tuning_creators": len(set(creator_ids)),
        },
        "seed": SEED,
        "baseline": baseline_score,
        "models": {
            "usual_result_baseline": baseline_score,
            "post_full_history_dropout": post_score,
            "unseen_5fold_full_history_dropout": cv_full_score,
            "unseen_5fold_3post_coldstart_dropout": cv_cold_score,
        },
        "slices": {
            "post_full_history_dropout": slice_post,
            "unseen_5fold_3post_coldstart_dropout": slice_cold,
        },
    }

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, separators=(",", ":"), sort_keys=False)
        handle.write("\n")
    return report


def _group_posts(posts):
    grouped = {}
    for post in posts:
        grouped.setdefault(post["channel_id"], []).append(post)
    return grouped


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tuning-only Influencer Intel benchmark v3")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="reports/tuning_influencer_v3.json")
    args = parser.parse_args(argv)
    report = run_benchmark(args.data_dir, args.output)
    print(json.dumps(
        {
            "post_full_history_dropout_mae": report["models"]["post_full_history_dropout"]["mae"],
            "unseen_5fold_3post_coldstart_dropout_mae": report["models"]["unseen_5fold_3post_coldstart_dropout"]["mae"],
        },
        separators=(",", ":"),
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
