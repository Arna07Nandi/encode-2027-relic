#!/usr/bin/env python3
"""Train and save seen-only offline artifacts (strictly posts < tuning_end).

Scope guarantee: uses ``load_seen_posts_before(data_dir, tuning_end)`` so
``final_test`` posts and ``unseen_creator_ids`` never enter training.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare_splits import parse_dt
from src.eval.tuning_scope import iso, load_seen_posts_before
from src.features.influencer_features import (
    InfluencerTextVectorizer,
    build_history_index,
    build_texts,
)
from src.pipeline.artifact_fit import group_posts
from src.pipeline.artifact_runner import run_training_jobs
from src.pipeline.artifact_store import (
    CAMPAIGN_AUDITOR,
    INFLUENCER_PLAN,
    INFLUENCER_POST,
    TREND_SCOUT,
)
from src.pipeline.date_cache import build_and_save_date_cache

SEED = 42
TRAIN_DRAW_SEED = 2025
N_TRAIN_DRAWS = 15
TOP_K = 60
MIN_CREATORS = 5
CQR_CAL_DAYS = 56


def train_artifacts(data_dir="data", artifacts_dir="artifacts", n_train_draws=N_TRAIN_DRAWS):
    started = time.time()
    data_dir, artifacts_dir = Path(data_dir), Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "splits.json", "r", encoding="utf-8") as handle:
        stamps = json.load(handle)["split_timestamps"]
    train_end = parse_dt(stamps["train_end_utc"])
    tuning_start = parse_dt(stamps["tuning_start_utc"])
    tuning_end = parse_dt(stamps["tuning_end_utc"])

    all_posts, seen, domains, unseen_count = load_seen_posts_before(data_dir, tuning_end)
    if any(post["published_at"] >= tuning_end for post in all_posts):
        raise RuntimeError("final_test leakage: post at or after tuning_end loaded")
    train_posts = [p for p in all_posts if p["published_at"] < train_end]
    calib_start = train_end - timedelta(days=CQR_CAL_DAYS)
    fit_train = [p for p in train_posts if p["published_at"] < calib_start]
    cqr_cal = [p for p in train_posts if p["published_at"] >= calib_start]

    history_index = build_history_index(history_by_creator=group_posts(train_posts))
    text_vectorizer = InfluencerTextVectorizer().fit(build_texts(fit_train + cqr_cal))
    state = {
        "fit_train": fit_train,
        "cqr_cal": cqr_cal,
        "history_index": history_index,
        "text_vectorizer": text_vectorizer,
        "train_posts": train_posts,
        "train_end": train_end,
        "train_by": group_posts(train_posts),
        "domains": domains,
        "artifacts_dir": artifacts_dir,
        "n_train_draws": n_train_draws,
        "train_draw_seed": TRAIN_DRAW_SEED,
        "top_k": TOP_K,
        "min_creators": MIN_CREATORS,
        "seed": SEED,
    }
    trained = run_training_jobs(state)
    post_meta, plan_meta = trained["post_meta"], trained["plan_meta"]
    trend_info, auditor_info = trained["trend_info"], trained["auditor_info"]

    plan_dates = []
    for i in range(5):
        date_t = tuning_start + timedelta(days=7 * i)
        if date_t + timedelta(days=28) > tuning_end:
            raise RuntimeError("tuning plan date leaves tuning window")
        plan_dates.append(date_t)
    cache_info = build_and_save_date_cache(artifacts_dir, all_posts, plan_dates)
    max_used = max((p["published_at"] for p in all_posts), default=None)
    manifest = {
        "version": 1,
        "generated_utc": iso(datetime.now(timezone.utc)),
        "seed": SEED,
        "train_draw_seed": TRAIN_DRAW_SEED,
        "train_draws": int(auditor_info["train_draws"]),
        "train_end_utc": iso(train_end),
        "tuning_end_utc": iso(tuning_end),
        "tuning_plan_dates": [iso(d) for d in plan_dates],
        "topics": list(trend_info["topics"]),
        "artifacts": {
            "influencer_post": {**post_meta, "file": INFLUENCER_POST},
            "influencer_plan": {**plan_meta, "file": INFLUENCER_PLAN},
            "trend_scout": {
                "file": TREND_SCOUT,
                "n_topics": int(trend_info["n_topics"]),
                "n_train_snapshots": int(trend_info["n_train_snapshots"]),
            },
            "campaign_auditor": {
                "file": CAMPAIGN_AUDITOR,
                "train_draws": int(auditor_info["train_draws"]),
                "train_seed": TRAIN_DRAW_SEED,
                "clean_risk_p90": float(auditor_info["clean_risk_p90"]),
            },
            "date_cache": cache_info,
        },
        "scope": {
            "excludes": ["final_test", "unseen_creator_ids"],
            "final_test_posts_loaded": 0,
            "unseen_posts_loaded": 0,
            "seen_creators": len(seen),
            "unseen_creators_excluded": unseen_count,
            "seen_posts_loaded": len(all_posts),
            "train_posts_used": len(train_posts),
            "fit_train_posts": len(fit_train),
            "cqr_cal_posts": len(cqr_cal),
            "max_post_published_at_utc": iso(max_used) if max_used else None,
            "tuning_end_utc": iso(tuning_end),
        },
    }
    from src.pipeline.artifact_store import save_manifest
    save_manifest(artifacts_dir, manifest)
    print(json.dumps({
        "status": "ok",
        "artifacts_dir": str(artifacts_dir),
        "elapsed_sec": round(time.time() - started, 2),
        "clean_risk_p90": float(auditor_info["clean_risk_p90"]),
        "topics": int(trend_info["n_topics"]),
        "tuning_plan_dates": len(plan_dates),
        "date_cache_dates": int(cache_info["n_dates"]),
    }, separators=(",", ":")))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train seen-only offline artifacts")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    args = parser.parse_args(argv)
    train_artifacts(args.data_dir, args.artifacts_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
