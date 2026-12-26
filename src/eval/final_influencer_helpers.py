"""Helpers for Agent 1 Influencer Intel final_test evaluation."""

import numpy as np

from src.eval.final_common import rnd
from src.eval.metrics import creator_bootstrap_ci, evaluate_influencer_intel
from src.features.influencer_features import assemble_features, extract_base_features

SEED, N_BOOT, MAX_COLD = 42, 1000, 3


def group_posts(posts):
    grouped = {}
    for post in posts:
        grouped.setdefault(post["channel_id"], []).append(post)
    return grouped


def base_kept(rows, history_index, cap):
    base = extract_base_features(
        rows, history_index=history_index, mode="post", max_history_posts=cap
    )
    meta_all = base["meta"]
    keep = [i for i, row in enumerate(meta_all) if row.get("target") is not None]
    meta = [meta_all[i] for i in keep]
    filtered = {
        "X": np.asarray(base["X"], dtype=np.float64)[keep],
        "feature_names": base["feature_names"],
        "meta": meta, "mode": "post", "max_history_posts": cap,
    }
    return filtered, meta, keep


def matrix(filtered, keep, texts, vectorizer, mode):
    if mode == "plan":
        return assemble_features(filtered, text_svd=None, mode="plan")["X"]
    kept_texts = [texts[i] for i in keep]
    svd = vectorizer.transform(kept_texts) if kept_texts else None
    return assemble_features(filtered, text_svd=svd, mode="post")["X"]


def score_slice(meta, X, model, q10, q90):
    y_true = np.asarray([row["target"] for row in meta], dtype=np.float64)
    n_allowed = np.asarray([row["n_allowed"] for row in meta], dtype=np.float64)
    vol = np.asarray([row["volatility_ratio"] for row in meta], dtype=np.float64)
    pred, low, high = model.predict(X, n_allowed=n_allowed, volatility_ratio=vol)
    met = evaluate_influencer_intel(y_true, pred, low, high)
    base_width = float(q90 - q10)
    width = float(met["mean_interval_width"])
    ids = [row["channel_id"] for row in meta]
    ci = creator_bootstrap_ci(
        ids, np.abs(y_true), np.abs(y_true - pred), n_boot=N_BOOT, seed=SEED
    )
    assert ci["n_boot"] == N_BOOT and ci["seed"] == SEED
    out = {
        "n": int(met["n"]), "n_creators": len(set(ids)),
        "mae": rnd(met["mae"]),
        "baseline_mae": rnd(float(np.mean(np.abs(y_true)))),
        "coverage": rnd(met["coverage"]),
        "coverage_in_band": bool(met["coverage_in_band"]),
        "mean_width": rnd(width), "baseline_mean_width": rnd(base_width),
        "width_reduction_pct": rnd(
            100.0 * (base_width - width) / base_width if base_width > 0 else 0.0, 2
        ),
        "creator_bootstrap_ci": {
            "mean_improvement": rnd(ci["mean_improvement"]),
            "ci_low": rnd(ci["ci_low"]), "ci_high": rnd(ci["ci_high"]),
            "clear_win": bool(ci["clear_win"]), "seed": SEED,
        },
    }
    return out, {"y_true": y_true, "pred": pred, "low": low, "high": high}


def breakdown(meta, arrays, creator_info, key):
    groups = {}
    for i, row in enumerate(meta):
        group = creator_info.get(row["channel_id"], {}).get(key, "unknown")
        groups.setdefault(group, []).append(i)
    y, p, lo, hi = (arrays[k] for k in ("y_true", "pred", "low", "high"))
    out = {}
    for group in sorted(groups):
        idx = np.asarray(groups[group], dtype=int)
        cov = float(np.mean((y[idx] >= lo[idx]) & (y[idx] <= hi[idx])))
        out[group] = {
            "n": int(idx.size),
            "mae": rnd(float(np.mean(np.abs(y[idx] - p[idx])))),
            "baseline_mae": rnd(float(np.mean(np.abs(y[idx])))),
            "coverage": rnd(cov),
            "coverage_in_band": bool(0.75 <= cov <= 0.85),
            "mean_width": rnd(float(np.mean(hi[idx] - lo[idx]))),
        }
    return out
