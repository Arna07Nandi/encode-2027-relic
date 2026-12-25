"""History-dropout augmentation for Influencer Intel cold-start training."""

import numpy as np

from src.features.influencer_features import (
    InfluencerTextVectorizer,
    build_history_index,
    build_texts,
)
from src.eval.run_tuning_influencer import build_designs


def _group_posts(posts):
    grouped = {}
    for post in posts:
        grouped.setdefault(post["channel_id"], []).append(post)
    return grouped


def _stratified_indices(creator_ids, ratio, seed):
    rng = np.random.default_rng(seed)
    by_creator = {}
    for idx, cid in enumerate(creator_ids):
        by_creator.setdefault(str(cid), []).append(idx)
    selected = []
    for cid in sorted(by_creator):
        indices = np.asarray(by_creator[cid], dtype=int)
        rng.shuffle(indices)
        n_select = int(round(float(ratio) * indices.size))
        if n_select < 0:
            n_select = 0
        if n_select > indices.size:
            n_select = indices.size
        selected.extend(int(x) for x in indices[:n_select])
    selected.sort()
    return selected


def _augment_design(full, cold, ratio, seed):
    if full["X"].shape[0] != cold["X"].shape[0]:
        raise ValueError("full and cold designs must have the same number of rows")
    creator_ids = [row["channel_id"] for row in full["meta"]]
    selected = _stratified_indices(creator_ids, ratio, seed)
    if selected:
        X = np.vstack([full["X"], cold["X"][selected]])
        y = np.concatenate([full["y"], cold["y"][selected]])
        n_allowed = np.concatenate([full["n_allowed"], cold["n_allowed"][selected]])
        vol = np.concatenate([full["volatility_ratio"], cold["volatility_ratio"][selected]])
        meta = full["meta"] + [cold["meta"][i] for i in selected]
    else:
        X, y = full["X"].copy(), full["y"].copy()
        n_allowed = full["n_allowed"].copy()
        vol = full["volatility_ratio"].copy()
        meta = list(full["meta"])
    return {
        "X": np.asarray(X, dtype=np.float64),
        "y": np.asarray(y, dtype=np.float64),
        "meta": meta,
        "n_allowed": np.asarray(n_allowed, dtype=np.float64),
        "volatility_ratio": np.asarray(vol, dtype=np.float64),
        "original_n": int(full["y"].size),
        "augmented_n": int(len(selected)),
        "total_n": int(np.asarray(y).size),
        "max_history_posts": 3,
    }


def build_history_dropout_design(
    fit_train,
    history_index=None,
    text_vectorizer=None,
    *,
    cqr_cal=None,
    seed=42,
    dropout_ratio=0.30,
    cal_dropout_ratio=None,
    mode="post",
):
    fit_posts = list(fit_train)
    if history_index is None:
        history_index = build_history_index(history_by_creator=_group_posts(fit_posts))
    if text_vectorizer is None:
        text_vectorizer = InfluencerTextVectorizer()
        cal_posts = [] if cqr_cal is None else list(cqr_cal)
        text_vectorizer.fit(build_texts(fit_posts + cal_posts))

    fit_full = build_designs(
        fit_posts, history_index, text_vectorizer, caps=(None,), include_plan=False
    )[None]["post"]
    fit_cold = build_designs(
        fit_posts, history_index, text_vectorizer, caps=(3,), include_plan=False
    )[3]["post"]
    fit_design = _augment_design(fit_full, fit_cold, dropout_ratio, seed)

    result = {
        "X": fit_design["X"],
        "y": fit_design["y"],
        "meta": fit_design["meta"],
        "n_allowed": fit_design["n_allowed"],
        "volatility_ratio": fit_design["volatility_ratio"],
        "original_n": fit_design["original_n"],
        "augmented_n": fit_design["augmented_n"],
        "total_n": fit_design["total_n"],
        "max_history_posts": 3,
        "dropout_ratio": float(dropout_ratio),
        "seed": int(seed),
    }

    if cqr_cal is not None:
        cal_posts = list(cqr_cal)
        cal_full = build_designs(
            cal_posts, history_index, text_vectorizer, caps=(None,), include_plan=False
        )[None]["post"]
        if cal_dropout_ratio is None:
            cal_design = {
                "X": cal_full["X"],
                "y": cal_full["y"],
                "meta": cal_full["meta"],
                "n_allowed": cal_full["n_allowed"],
                "volatility_ratio": cal_full["volatility_ratio"],
                "original_n": int(cal_full["y"].size),
                "augmented_n": 0,
                "total_n": int(cal_full["y"].size),
                "max_history_posts": None,
            }
        else:
            cal_cold = build_designs(
                cal_posts, history_index, text_vectorizer, caps=(3,), include_plan=False
            )[3]["post"]
            cal_design = _augment_design(
                cal_full, cal_cold, float(cal_dropout_ratio), int(seed) + 1
            )
            cal_design["dropout_ratio"] = float(cal_dropout_ratio)
        result["cal"] = cal_design
        result["cal_X"] = cal_design["X"]
        result["cal_y"] = cal_design["y"]
        result["cal_meta"] = cal_design["meta"]
        result["cal_n_allowed"] = cal_design["n_allowed"]
        result["cal_volatility_ratio"] = cal_design["volatility_ratio"]

    return result
