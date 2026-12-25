import sys
from pathlib import Path

import numpy as np

from datetime import datetime, timedelta, timezone

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.influencer_slice_metrics import compute_slice_metrics
from src.features.influencer_features import build_history_index
from src.models.influencer_dropout import build_history_dropout_design
from src.models.trend_features import build_topic_vocab
from src.models.trend_stopwords import STOPWORDS, canonicalize_topic_token


def test_canonicalize_topic_token():
    assert canonicalize_topic_token("beginners") == "beginner"
    assert canonicalize_topic_token("games") == "game"
    assert canonicalize_topic_token("deals") == "deal"
    assert canonicalize_topic_token("fitness") == "fitness"
    assert canonicalize_topic_token("wireless") == "wireless"
    assert canonicalize_topic_token("series") == "series"
    assert canonicalize_topic_token("windows") == "windows"
    for word in ("tips", "tricks", "hacks"):
        assert canonicalize_topic_token(word) in STOPWORDS


def test_residual_generic_words_excluded():
    posts = []
    for i in range(5):
        posts.append(
            {
                "video_id": f"v{i}",
                "channel_id": f"c{i}",
                "published_at": "2025-01-01T00:00:00Z",
                "title": "black mode air gen light",
                "tags": ["black", "mode", "air", "gen", "light"],
            }
        )
    vocab = build_topic_vocab(posts, top_k=60, min_creators=1)
    for word in ("black", "mode", "air", "gen", "light"):
        assert word not in vocab
        assert word in STOPWORDS


def test_build_history_dropout_design_expansion():
    from src.eval.run_tuning_influencer import load_seen_posts, split_train_tuning, chronologically_split_train

    data_dir = REPO_ROOT / "data"
    posts, seen_ids, unseen_count, splits = load_seen_posts(data_dir)
    train, tuning, train_end = split_train_tuning(posts, splits)
    fit_train, calib = chronologically_split_train(train, train_end)
    fit_train = fit_train[:300]
    history_index = build_history_index(history_by_creator={cid: [p for p in fit_train if p["channel_id"] == cid] for cid in {p["channel_id"] for p in fit_train}})
    design = build_history_dropout_design(fit_train, history_index, None, cqr_cal=calib[:100], seed=42, dropout_ratio=0.30)
    assert design["original_n"] > 0
    assert design["total_n"] >= design["original_n"]
    ratio = design["total_n"] / design["original_n"]
    assert 1.2 <= ratio <= 1.4
    assert design["max_history_posts"] == 3
    assert design["augmented_n"] > 0


def test_influencer_slice_metrics_counts():
    rows = [
        {"channel_id": "a", "domain": "gaming_tech", "subscriber_band": "<10k"},
        {"channel_id": "b", "domain": "lifestyle", "subscriber_band": "1M+"},
        {"channel_id": "c", "domain": "gaming_tech", "subscriber_band": "50k-249,999"},
    ]
    y_true = np.asarray([1.0, 2.0, 3.0])
    y_pred = np.asarray([1.1, 1.9, 3.2])
    y_low = np.asarray([0.5, 1.5, 2.5])
    y_high = np.asarray([1.5, 2.5, 3.5])
    result = compute_slice_metrics(rows, y_true, y_pred, y_low, y_high)
    domain_counts = [v["n"] for v in result["domain"].values()]
    band_counts = [v["n"] for v in result["subscriber_band"].values()]
    assert sum(domain_counts) == 3
    assert sum(band_counts) == 3
    assert len(result["subscriber_band"]) >= 1
