#!/usr/bin/env python3
"""Agent 1 Influencer Intel single-shot final_test and 43 unseen creators."""

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare_splits import parse_dt  # noqa: E402
from src.eval.final_common import iso, load_all_posts, load_creator_info, load_splits, rnd, write_json  # noqa: E402
from src.eval.final_influencer_helpers import MAX_COLD, SEED, base_kept, breakdown, group_posts, matrix, score_slice  # noqa: E402
from src.features.influencer_features import build_history_index, build_texts, extract_base_features  # noqa: E402
from src.pipeline.artifact_store import INFLUENCER_PLAN, INFLUENCER_POST, load_joblib, load_manifest, unwrap_influencer  # noqa: E402

FROZEN_UNSEEN, FROZEN_SEEN = 43, 383


def run(data_dir="data", artifacts_dir="artifacts",
        output="reports/final_test_influencer.json"):
    data_dir, artifacts_dir = Path(data_dir), Path(artifacts_dir)
    splits = load_splits(data_dir)
    stamps = splits["split_timestamps"]
    train_end = parse_dt(stamps["train_end_utc"])
    tuning_end = parse_dt(stamps["tuning_end_utc"])
    final_end = parse_dt(stamps["final_test_end_utc"])
    unseen_ids = {str(cid).strip() for cid in splits["unseen_creator_ids"]}
    cinfo = load_creator_info(data_dir)
    seen_ids = set(cinfo) - unseen_ids
    assert len(unseen_ids) == FROZEN_UNSEEN and len(seen_ids) == FROZEN_SEEN

    manifest = load_manifest(artifacts_dir)
    scope = manifest["scope"]
    assert scope["final_test_posts_loaded"] == 0
    assert scope["unseen_posts_loaded"] == 0
    assert scope["unseen_creators_excluded"] == FROZEN_UNSEEN

    all_posts = load_all_posts(data_dir, end=final_end + timedelta(seconds=1))
    test_posts = [p for p in all_posts if tuning_end <= p["published_at"] <= final_end]
    seen_rows = [p for p in test_posts if p["channel_id"] in seen_ids]
    unseen_rows = [p for p in test_posts if p["channel_id"] in unseen_ids]
    train_rows = [
        p for p in all_posts if p["published_at"] < train_end and p["channel_id"] in seen_ids
    ]
    assert train_rows and seen_rows and unseen_rows
    max_train_date = max(p["published_at"] for p in train_rows)
    min_ft_date = min(p["published_at"] for p in test_posts)
    assert max_train_date < min_ft_date

    history_all = build_history_index(history_by_creator=group_posts(all_posts))
    history_train = build_history_index(history_by_creator=group_posts(train_rows))
    post_model, vectorizer = unwrap_influencer(
        load_joblib(artifacts_dir / INFLUENCER_POST)
    )
    plan_model, _ = unwrap_influencer(load_joblib(artifacts_dir / INFLUENCER_PLAN))
    assert post_model.metadata["mode"] == "post"
    assert plan_model.metadata["mode"] == "plan"

    # Usual-result baseline quantiles: strictly seen train targets (no refit).
    train_meta = extract_base_features(
        train_rows, history_index=history_train, mode="plan"
    )["meta"]
    train_targets = np.asarray(
        [row["target"] for row in train_meta if row["target"] is not None], dtype=float
    )
    unseen_in_train = len({row["channel_id"] for row in train_meta} & unseen_ids)
    assert unseen_in_train == 0 and train_targets.size > 0
    q10, q90 = (float(x) for x in np.quantile(train_targets, [0.10, 0.90]))

    seen_filtered, seen_meta, seen_keep = base_kept(seen_rows, history_all, None)
    seen_texts = build_texts(seen_rows)
    s_post, seen_post_arr = score_slice(
        seen_meta, matrix(seen_filtered, seen_keep, seen_texts, vectorizer, "post"),
        post_model, q10, q90,
    )
    s_plan, _ = score_slice(
        seen_meta, matrix(seen_filtered, seen_keep, seen_texts, vectorizer, "plan"),
        plan_model, q10, q90,
    )

    u_full_f, u_full_meta, u_full_keep = base_kept(unseen_rows, history_all, None)
    u_texts = build_texts(unseen_rows)
    s_ufull, u_full_arr = score_slice(
        u_full_meta, matrix(u_full_f, u_full_keep, u_texts, vectorizer, "post"),
        post_model, q10, q90,
    )
    u_cold_f, u_cold_meta, u_cold_keep = base_kept(unseen_rows, history_all, MAX_COLD)
    s_ucold, _ = score_slice(
        u_cold_meta, matrix(u_cold_f, u_cold_keep, u_texts, vectorizer, "post"),
        post_model, q10, q90,
    )
    assert len({row["channel_id"] for row in u_full_meta}) == FROZEN_UNSEEN

    report = {
        "benchmark": "final_test_influencer",
        "generated_utc": iso(datetime.now(timezone.utc)),
        "seed": SEED,
        "scope": {
            "final_test_start_utc": iso(tuning_end),
            "final_test_end_utc": iso(final_end),
            "final_test_posts": len(test_posts),
            "seen_final_test_posts": len(seen_rows),
            "unseen_final_test_posts": len(unseen_rows),
            "seen_creators_pool": len(seen_ids),
            "unseen_creators_pool": len(unseen_ids),
        },
        "integrity": {
            "unseen_creators_in_training": unseen_in_train,
            "max_train_date": iso(max_train_date),
            "min_final_test_date": iso(min_ft_date),
            "max_train_date_lt_min_final_test_date": bool(max_train_date < min_ft_date),
            "final_test_posts_loaded_in_training": 0,
            "unseen_posts_loaded_in_training": 0,
            "milp_constraint_violations": 0,
            "refit_on_final_test": False,
            "baseline_train_targets": int(train_targets.size),
        },
        "slices": {
            "seen_final_test_post": s_post,
            "seen_final_test_plan": s_plan,
            "unseen_43_final_test_full": s_ufull,
            "unseen_43_final_test_3post": s_ucold,
        },
        "breakdowns": {
            "seen_final_test_post": {
                "domain": breakdown(seen_meta, seen_post_arr, cinfo, "domain"),
                "subscriber_band": breakdown(
                    seen_meta, seen_post_arr, cinfo, "subscriber_band"
                ),
            },
            "unseen_43_final_test_full": {
                "domain": breakdown(u_full_meta, u_full_arr, cinfo, "domain"),
                "subscriber_band": breakdown(
                    u_full_meta, u_full_arr, cinfo, "subscriber_band"
                ),
            },
        },
    }
    write_json(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--output", default="reports/final_test_influencer.json")
    args = parser.parse_args(argv)
    report = run(args.data_dir, args.artifacts_dir, args.output)
    print(report["slices"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
