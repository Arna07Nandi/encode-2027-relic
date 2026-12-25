"""Small helpers for offline artifact bundles and manifest files."""

import json
from pathlib import Path

import joblib

MANIFEST_NAME = "manifest.json"
INFLUENCER_POST = "influencer_post.joblib"
INFLUENCER_PLAN = "influencer_plan.joblib"
TREND_SCOUT = "trend_scout.joblib"
CAMPAIGN_AUDITOR = "campaign_auditor.joblib"
DATE_CACHE = "date_cache.joblib"


def save_joblib(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, str(path))
    return path


def load_joblib(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required artifact file: {path}. "
            "Run `python src/pipeline/train_artifacts.py` to generate artifacts."
        )
    return joblib.load(str(path))


def wrap_influencer(model, text_vectorizer):
    return {"model": model, "text_vectorizer": text_vectorizer}


def unwrap_influencer(payload):
    if isinstance(payload, dict) and "model" in payload:
        return payload["model"], payload.get("text_vectorizer")
    return payload, None


def save_manifest(artifacts_dir, manifest):
    path = Path(artifacts_dir) / MANIFEST_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, separators=(",", ":"), sort_keys=False)
        handle.write("\n")
    return path


def load_manifest(artifacts_dir):
    path = Path(artifacts_dir) / MANIFEST_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required artifact file: {path}. "
            "Run `python src/pipeline/train_artifacts.py` to generate artifacts."
        )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
