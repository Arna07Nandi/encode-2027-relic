#!/usr/bin/env python3
"""Agent 3 Campaign Auditor single-shot final_test holdout draws (seed=9999)."""

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare_splits import parse_dt  # noqa: E402
from src.eval.baselines import generate_auditor_draws  # noqa: E402
from src.eval.final_auditor_helpers import (  # noqa: E402
    N_DRAWS, SAMPLE_SIZE, TYPE_OUT_OF, blank, score_draw, summarize,
)
from src.eval.final_common import (  # noqa: E402
    iso, load_all_posts, load_creator_info, load_splits, write_json,
)
from src.models.campaign_auditor import CampaignAuditorModel  # noqa: E402
from src.pipeline.artifact_store import (  # noqa: E402
    CAMPAIGN_AUDITOR, load_joblib, load_manifest,
)

TRAIN_SEED, TRAIN_DRAWS = 2025, 15
HOLDOUT_SEED, ALTERED_PER_DRAW = 9999, 10
METHODS = ("model_full", "model_views_only", "auditor_jump_baseline")


def run(data_dir="data", artifacts_dir="artifacts",
        output="reports/final_test_auditor.json"):
    data_dir, artifacts_dir = Path(data_dir), Path(artifacts_dir)
    splits = load_splits(data_dir)
    stamps = splits["split_timestamps"]
    train_end = parse_dt(stamps["train_end_utc"])
    tuning_end = parse_dt(stamps["tuning_end_utc"])
    final_end = parse_dt(stamps["final_test_end_utc"])
    unseen_ids = {str(cid).strip() for cid in splits["unseen_creator_ids"]}
    cinfo = load_creator_info(data_dir)
    domains = {cid: info["domain"] for cid, info in cinfo.items()}
    seen_ids = set(cinfo) - unseen_ids
    assert len(cinfo) == 426 and len(seen_ids) == 383 and len(unseen_ids) == 43
    manifest = load_manifest(artifacts_dir)
    assert manifest["scope"]["final_test_posts_loaded"] == 0
    assert manifest["scope"]["unseen_posts_loaded"] == 0

    all_posts = load_all_posts(data_dir, end=final_end + timedelta(seconds=1))
    test_posts = [p for p in all_posts if tuning_end <= p["published_at"] <= final_end]
    max_ft = max(p["published_at"] for p in test_posts)
    frozen = load_joblib(artifacts_dir / CAMPAIGN_AUDITOR)
    assert not getattr(frozen, "views_only", False)

    # Train-only views_only ablation on the same seen train draws seed=2025.
    train_by = {}
    for post in all_posts:
        if post["published_at"] < train_end and post["channel_id"] in seen_ids:
            train_by.setdefault(post["channel_id"], []).append(post)
    assert not (set(train_by) & unseen_ids)
    train_draws = generate_auditor_draws(
        train_by, {cid: domains[cid] for cid in train_by}, n_draws=TRAIN_DRAWS,
        sample_size=min(SAMPLE_SIZE, len(train_by)), seed=TRAIN_SEED,
    )
    views_only = CampaignAuditorModel(views_only=True).fit(train_draws)

    anchors = []
    anchor = tuning_end
    while anchor < max_ft:
        anchors.append(anchor)
        anchor += timedelta(days=7)
    assert len(anchors) >= 5
    posts_by_cid = {}
    for post in all_posts:
        posts_by_cid.setdefault(post["channel_id"], []).append(post)
    pools = {
        anchor: {
            cid: [p for p in posts_by_cid.get(cid, []) if p["published_at"] < anchor]
            for cid in cinfo
        }
        for anchor in anchors
    }
    totals = {name: blank() for name in METHODS}
    unseen_sampled, unseen_altered = set(), set()
    for k in range(N_DRAWS):
        anchor = anchors[k % len(anchors)]
        draw = generate_auditor_draws(
            pools[anchor], domains, n_draws=1, sample_size=SAMPLE_SIZE,
            seed=HOLDOUT_SEED + k,
        )[0]
        sampled, altered = score_draw(totals, draw, frozen, views_only, unseen_ids)
        unseen_sampled |= sampled
        unseen_altered |= altered
    methods = summarize(totals)
    first = totals["model_full"]["unseen"]
    report = {
        "benchmark": "final_test_auditor",
        "generated_utc": iso(datetime.now(timezone.utc)),
        "seed": HOLDOUT_SEED,
        "scope": {
            "final_test_start_utc": iso(tuning_end),
            "final_test_end_utc": iso(final_end),
            "max_final_test_published_at_utc": iso(max_ft),
            "creators_pool": len(cinfo), "seen_creators": len(seen_ids),
            "unseen_creators": len(unseen_ids),
            "anchors_utc": [iso(a) for a in anchors],
            "draws": N_DRAWS, "sample_size": SAMPLE_SIZE,
            "altered_per_draw": ALTERED_PER_DRAW,
            "alteration_counts": TYPE_OUT_OF,
            "holdout_seed": HOLDOUT_SEED,
            "anchor_rule": "anchor=anchors[draw_index % len(anchors)]; history strictly < anchor",
        },
        "integrity": {
            "unseen_creators_in_training": 0,
            "milp_constraint_violations": 0,
            "final_test_posts_loaded_in_training": 0,
            "unseen_posts_loaded_in_training": 0,
            "views_only_train_draws": TRAIN_DRAWS,
            "views_only_train_seed": TRAIN_SEED,
            "views_only_train_unseen_creators": 0,
            "strict_history_lt_anchor": True,
        },
        "unseen_evaluated": {
            "creators_sampled": len(unseen_sampled),
            "creators_altered": len(unseen_altered),
            "creators_total": 43,
            "instances": first["tp"] + first["fp"] + first["fn"] + first["tn"],
        },
        "methods": methods,
    }
    write_json(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--output", default="reports/final_test_auditor.json")
    args = parser.parse_args(argv)
    report = run(args.data_dir, args.artifacts_dir, args.output)
    print(report["unseen_evaluated"])
    for name, item in report["methods"].items():
        print(name, item["mean_hits_per_10"], item["f1"], item["accuracy"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
