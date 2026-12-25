"""Training helpers for seen-only offline artifacts."""

import numpy as np

from src.features.influencer_features import (
    assemble_features,
    build_texts,
    extract_base_features,
)
from src.models.influencer_dropout import build_history_dropout_design
from src.models.influencer_intel import InfluencerIntelModel


def group_posts(posts):
    grouped = {}
    for post in posts:
        grouped.setdefault(post["channel_id"], []).append(post)
    return grouped


def _designs(rows, history_index, text_vectorizer):
    base = extract_base_features(rows, mode="post", history_index=history_index)
    meta_all = base["meta"]
    keep = [i for i, row in enumerate(meta_all) if row.get("target") is not None]
    meta = [meta_all[i] for i in keep]
    base_x = np.asarray(base["X"], dtype=float)[keep]
    base_filtered = {**base, "X": base_x, "meta": meta, "mode": "post"}
    texts = build_texts(rows)
    text_svd = text_vectorizer.transform([texts[i] for i in keep])
    post_x = assemble_features(base_filtered, text_svd=text_svd, mode="post")["X"]
    plan_x = assemble_features(base_filtered, text_svd=None, mode="plan")["X"]
    y = np.asarray([row["target"] for row in meta], dtype=float)
    n_allowed = np.asarray([row["n_allowed"] for row in meta], dtype=float)
    vol = np.asarray([row["volatility_ratio"] for row in meta], dtype=float)
    return post_x, plan_x, y, n_allowed, vol


def fit_influencer_pair(fit_train, cqr_cal, history_index, text_vectorizer, seed=42,
                        use_history_dropout=False):
    xf_post, xf_plan, yf, _, _ = _designs(fit_train, history_index, text_vectorizer)
    xc_post, xc_plan, yc, n_allowed, vol = _designs(
        cqr_cal, history_index, text_vectorizer
    )
    if use_history_dropout:
        design = build_history_dropout_design(
            fit_train, history_index, text_vectorizer, cqr_cal=cqr_cal,
            seed=seed, dropout_ratio=0.30, cal_dropout_ratio=0.25,
        )
        post = InfluencerIntelModel(mode="post", seed=seed, n_jobs=1)
        post.fit(
            design["X"], design["y"], design["cal_X"], design["cal_y"],
            n_allowed=design["cal_n_allowed"],
            volatility_ratio=design["cal_volatility_ratio"],
        )
        post_meta = {
            "mode": "post", "history_dropout": True,
            "n_train_rows": int(len(design["y"])),
            "n_calib_rows": int(len(design["cal_y"])),
        }
    else:
        post = InfluencerIntelModel(mode="post", seed=seed, n_jobs=1)
        post.fit(xf_post, yf, xc_post, yc, n_allowed=n_allowed, volatility_ratio=vol)
        post_meta = {"mode": "post", "history_dropout": False,
                     "n_train_rows": int(len(yf)), "n_calib_rows": int(len(yc))}
    plan = InfluencerIntelModel(mode="plan", seed=seed, n_jobs=1)
    plan.fit(xf_plan, yf, xc_plan, yc, n_allowed=n_allowed, volatility_ratio=vol)
    plan_meta = {"mode": "plan", "n_train_rows": int(len(yf)), "n_calib_rows": int(len(yc))}
    return post, post_meta, plan, plan_meta
