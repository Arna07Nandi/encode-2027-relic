#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare_splits import parse_dt
from src.eval.tuning_scope import iso, load_seen_posts_before
from src.eval.tuning_trend_scout import run_trend_scout
from src.models.trend_stopwords import STOPWORDS

RESIDUAL = {"black", "mode", "air", "gen", "light"}


def run(data_dir="data", output="reports/tuning_trend_v3.json"):
    with open(Path(data_dir) / "splits.json", "r", encoding="utf-8") as handle:
        stamps = json.load(handle)["split_timestamps"]
    train_end = parse_dt(stamps["train_end_utc"])
    tuning_start = parse_dt(stamps["tuning_start_utc"])
    tuning_end = parse_dt(stamps["tuning_end_utc"])
    all_posts, seen, domains, unseen_count = load_seen_posts_before(data_dir, tuning_end)
    train_posts = [p for p in all_posts if p["published_at"] < train_end]
    result = run_trend_scout(train_posts, all_posts, train_end, tuning_start, tuning_end)
    topics = result["vocab"]["topics"]
    residual_hits = [w for w in topics if w in STOPWORDS or w in RESIDUAL]
    plural_dupes = []
    seen_canonical = set()
    for topic in topics:
        if topic in seen_canonical:
            plural_dupes.append(topic)
        seen_canonical.add(topic)
    checks = {
        "min_eligible_topics_per_date": all(
            r["n_eligible_topics"] >= 40 for r in result["per_date"]
        ),
        "zero_residual_filler": len(residual_hits) == 0,
        "zero_plural_duplicates": len(plural_dupes) == 0,
        "residual_hits": residual_hits,
        "plural_duplicates": plural_dupes,
    }
    report = {
        "benchmark": "tuning_trend_v3",
        "generated_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": {
            "excludes": ["final_test", "unseen_creator_ids"],
            "seen_creators": len(seen),
            "unseen_creators": unseen_count,
        },
        "checks": checks,
        **result,
    }
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, separators=(",", ":"), sort_keys=False)
        handle.write("\n")
    print(json.dumps(checks, separators=(",", ":")))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="reports/tuning_trend_v3.json")
    args = parser.parse_args(argv)
    run(args.data_dir, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
