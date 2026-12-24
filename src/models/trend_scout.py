"""Trend Scout (Agent 2): ridge + shallow LightGBM 4-week topic growth model.

Public trend helpers are re-exported from trend_features.py. Training snapshots
obey t + 28d <= train_end; prediction uses posts strictly before t.
"""

import json
import math
from datetime import timedelta
from pathlib import Path

import numpy as np
from lightgbm import Booster, LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.models.trend_features import (  # noqa: F401
    MIN_ELIGIBLE_TOPICS,
    MIN_TOPIC_CREATORS,
    PANEL_FEATURES,
    SMOOTHING,
    TOP_K_DEFAULT,
    WINDOW_DAYS,
    build_topic_index,
    build_topic_vocab,
    count_topic_posts,
    iso,
    panel_features_at,
    to_dt,
)
from src.models.trend_features import _panel_and_counts

TRAIN_WARMUP_DAYS = 112


class TrendScoutModel:
    """Ridge + shallow LightGBM blend over 60-topic weekly panel snapshots."""

    def __init__(self, top_k=TOP_K_DEFAULT, min_creators=MIN_TOPIC_CREATORS,
                 alpha=1.0, blend_weight=0.5, min_eligible=MIN_ELIGIBLE_TOPICS,
                 random_state=42):
        if not 0.0 <= float(blend_weight) <= 1.0:
            raise ValueError("blend_weight must be in [0, 1]")
        self.top_k, self.min_creators = top_k, min_creators
        self.alpha, self.blend_weight = float(alpha), float(blend_weight)
        self.min_eligible, self.random_state = min_eligible, int(random_state)
        self.topics_, self.feature_names_ = [], list(PANEL_FEATURES)
        self.snapshot_dates_, self.is_fitted_ = [], False

    def fit(self, train_posts, train_end, snapshots=None):
        train_end = to_dt(train_end)
        posts = [p for p in train_posts if to_dt(p.get("published_at")) < train_end]
        if not posts:
            raise ValueError("train_posts has no posts before train_end")
        topics = build_topic_vocab(posts, self.top_k, self.min_creators)
        if not topics:
            raise ValueError("No topics pass min_creators on train posts")
        index = build_topic_index(posts, topics)
        if snapshots is None:
            first = min(to_dt(p.get("published_at")) for p in posts)
            t, end = first + timedelta(days=TRAIN_WARMUP_DAYS), train_end - timedelta(days=WINDOW_DAYS)
            snapshots = []
            while t <= end:
                snapshots.append(t)
                t += timedelta(days=7)
        dates = sorted({
            to_dt(raw) for raw in snapshots
            if to_dt(raw) + timedelta(days=WINDOW_DAYS) <= train_end
        })
        X, y, used = [], [], []
        for t in dates:
            panel = _panel_and_counts(index, t, topics, self.min_eligible, need_next=True)
            eligible = panel["eligible_topics"]
            if len(eligible) < min(self.min_eligible, len(topics)):
                continue
            for token in eligible:
                p4, n4 = panel["prev_4w"][token], panel["next_4w"][token]
                X.append(panel["features"][token])
                y.append(math.log((n4 + SMOOTHING) / (p4 + SMOOTHING)))
            used.append(t)
        if not used:
            raise ValueError("No eligible training snapshots with t + 28d <= train_end")
        X_arr, y_arr = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.topics_, self.feature_names_ = list(topics), list(PANEL_FEATURES)
        self.scaler_ = StandardScaler().fit(X_arr)
        ridge = Ridge(alpha=self.alpha).fit(self.scaler_.transform(X_arr), y_arr)
        self.ridge_coef_ = ridge.coef_.astype(float)
        self.ridge_intercept_ = float(ridge.intercept_)
        self.lgb_ = LGBMRegressor(
            max_depth=3, num_leaves=7, n_estimators=120, learning_rate=0.05,
            min_child_samples=20, n_jobs=1, random_state=self.random_state,
            verbose=-1, deterministic=True, force_col_wise=True,
        ).fit(X_arr, y_arr)
        self.snapshot_dates_, self.is_fitted_ = used, True
        return self

    def _predict_rows(self, rows):
        X = np.asarray(rows, dtype=float)
        ridge = self.scaler_.transform(X) @ self.ridge_coef_ + self.ridge_intercept_
        return self.blend_weight * ridge + (1.0 - self.blend_weight) * np.asarray(
            self.lgb_.predict(X), dtype=float
        )

    def predict_growth(self, date_t, posts_before_t):
        if not self.is_fitted_:
            raise RuntimeError("TrendScoutModel is not fitted")
        t = to_dt(date_t)
        filtered = [p for p in posts_before_t if to_dt(p.get("published_at")) < t]
        index = build_topic_index(filtered, self.topics_)
        panel = _panel_and_counts(index, t, self.topics_, self.min_eligible)
        eligible = panel["eligible_topics"]
        if not eligible:
            return {"date_utc": iso(t), "eligible_topics": [],
                    "predicted_log_growth": {}, "predicted_growth": {}, "counts": {}}
        preds = self._predict_rows([panel["features"][token] for token in eligible])
        log_map = {token: float(v) for token, v in zip(eligible, preds)}
        return {
            "date_utc": iso(t), "eligible_topics": eligible,
            "predicted_log_growth": log_map,
            "predicted_growth": {k: float(math.exp(v)) for k, v in log_map.items()},
            "counts": {
                token: {"prev_4w": panel["prev_4w"][token], "prev_8w_to_4w": panel["prev_8w_to_4w"][token]}
                for token in eligible
            },
        }

    def predict_top10(self, date_t, posts_before_t, n=10):
        pred = self.predict_growth(date_t, posts_before_t)
        ordered = sorted(pred["predicted_log_growth"].items(), key=lambda item: (-item[1], item[0]))
        return [token for token, _ in ordered[:n]]

    def save(self, path):
        if not self.is_fitted_:
            raise RuntimeError("TrendScoutModel is not fitted")
        state = {
            "version": 1, "top_k": self.top_k, "min_creators": self.min_creators,
            "alpha": self.alpha, "blend_weight": self.blend_weight,
            "min_eligible": self.min_eligible, "random_state": self.random_state,
            "topics": list(self.topics_), "feature_names": list(self.feature_names_),
            "scaler_mean": [float(x) for x in self.scaler_.mean_],
            "scaler_scale": [float(x) for x in self.scaler_.scale_],
            "ridge_coef": [float(x) for x in self.ridge_coef_],
            "ridge_intercept": self.ridge_intercept_,
            "lgb_model_str": self.lgb_.booster_.model_to_string(),
            "snapshot_dates_utc": [iso(t) for t in self.snapshot_dates_],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, sort_keys=False)
            handle.write("\n")

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
        model = cls(
            top_k=state["top_k"], min_creators=state["min_creators"],
            alpha=state["alpha"], blend_weight=state["blend_weight"],
            min_eligible=state["min_eligible"], random_state=state["random_state"],
        )
        model.topics_ = list(state["topics"])
        model.feature_names_ = list(state["feature_names"])
        model.scaler_ = StandardScaler()
        model.scaler_.mean_ = np.asarray(state["scaler_mean"], dtype=float)
        model.scaler_.scale_ = np.asarray(state["scaler_scale"], dtype=float)
        model.scaler_.var_ = model.scaler_.scale_ ** 2
        model.scaler_.n_features_in_ = len(model.feature_names_)
        model.ridge_coef_ = np.asarray(state["ridge_coef"], dtype=float)
        model.ridge_intercept_ = float(state["ridge_intercept"])
        model.lgb_ = Booster(model_str=state["lgb_model_str"])
        model.snapshot_dates_ = [to_dt(x) for x in state.get("snapshot_dates_utc", [])]
        model.is_fitted_ = True
        return model
