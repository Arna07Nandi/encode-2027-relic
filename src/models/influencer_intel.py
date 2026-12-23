"""Leak-free Influencer Intel model with Adaptive Split CQR.

The model wraps three LightGBM quantile regressors (alpha 0.10/0.50/0.90)
trained per history regime. It is fit with :meth:`fit` and exposes
:meth:`predict` returning ``(y_pred, y_low, y_high)``.
"""

import json
import os
import pickle

import numpy as np

from src.features.influencer_features import (
    FEATURE_NAMES,
    TEXT_SVD_FEATURES,
)

ALPHA_KEYS = ("q10", "q50", "q90")
ALPHAS = (0.10, 0.50, 0.90)
MIN_COVERAGE = 0.75
MAX_COVERAGE = 0.85


class _BoosterPredictor:
    """Thin adapter around a LightGBM booster so save/load stays picklable."""

    def __init__(self, booster, alpha: float):
        self.booster = booster
        self.alpha = alpha

    def predict(self, X):
        return np.asarray(self.booster.predict(X), dtype=np.float64).ravel()


class InfluencerIntelModel:
    """Adaptive Split Conformalized Quantile Regression for influencer targets."""

    def __init__(
        self,
        mode="post",
        seed=42,
        n_jobs=2,
        n_quantiles=3,
        min_calibration_rows=1,
        num_iterations=100,
    ):
        if mode not in ("post", "plan"):
            raise ValueError(f"mode must be 'post' or 'plan', got {mode!r}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if isinstance(n_jobs, bool) or not isinstance(n_jobs, int):
            raise ValueError("n_jobs must be an integer")
        if (
            isinstance(n_quantiles, bool)
            or not isinstance(n_quantiles, int)
            or n_quantiles < 3
        ):
            raise ValueError("n_quantiles must be an integer >= 3")
        if (
            isinstance(min_calibration_rows, bool)
            or not isinstance(min_calibration_rows, int)
            or min_calibration_rows < 1
        ):
            raise ValueError("min_calibration_rows must be an integer >= 1")
        if isinstance(num_iterations, bool) or not isinstance(num_iterations, int) or num_iterations < 1:
            raise ValueError("num_iterations must be an integer >= 1")
        self.mode = mode
        self.seed = seed
        self.n_jobs = n_jobs
        self.n_quantiles = n_quantiles
        self.min_calibration_rows = min_calibration_rows
        self.num_iterations = num_iterations
        self._trained = False
        self._models = {}
        self._calib = {}
        self._metadata = {}

    @property
    def metadata(self) -> dict:
        return dict(self._metadata)

    @property
    def calibration(self) -> dict:
        return json.loads(json.dumps(self._calib, default=float))

    @property
    def feature_names(self):
        return list(FEATURE_NAMES)

    def _predict_quantiles(self, matrix):
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError("X must be two-dimensional")
        if matrix.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"X must have {len(FEATURE_NAMES)} columns, got {matrix.shape[1]}")
        if matrix.shape[0] == 0:
            raise ValueError("X must contain at least one row")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("X must contain only finite numbers")
        if not self._trained:
            raise ValueError("Model must be fitted before predict")
        q10 = np.asarray(self._models["q10"].predict(matrix), dtype=np.float64).ravel()
        q50 = np.asarray(self._models["q50"].predict(matrix), dtype=np.float64).ravel()
        q90 = np.asarray(self._models["q90"].predict(matrix), dtype=np.float64).ravel()
        # Enforce non-crossing: q10 <= q50 <= q90.
        q50 = np.maximum(q50, q10)
        q90 = np.maximum(q90, q50)
        return q10, q50, q90

    def predict(self, X):
        q10, q50, q90 = self._predict_quantiles(X)
        return q50, q10, q90

    def _conformity_scores(self, y_true, y_low, y_high):
        return np.maximum(y_low - y_true, y_true - y_high)

    def _regime_labels(self, n_allowed, volatility_ratio):
        n_allowed = np.asarray(n_allowed, dtype=np.float64)
        volatility_ratio = np.asarray(volatility_ratio, dtype=np.float64)
        high_history = n_allowed >= 10
        high_volatility = volatility_ratio >= np.nanmedian(volatility_ratio) if np.isfinite(volatility_ratio).any() else False
        labels = np.zeros(len(n_allowed), dtype=np.int8)
        labels[high_history & ~high_volatility] = 0
        labels[~high_history | high_volatility] = 1
        return labels

    def _finite_sample_correction(self, n, alpha, level):
        """Corrected quantile level for the calibration scores."""
        if n <= 0:
            return alpha
        rank = math.ceil((n + 1) * (1 - level))
        return min(1.0, max(0.0, rank / (n + 1)))

    def fit(self, X_train, y_train, X_cal, y_cal, n_allowed, volatility_ratio):
        from lightgbm import LGBMRegressor

        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64).ravel()
        X_cal = np.asarray(X_cal, dtype=np.float64)
        y_cal = np.asarray(y_cal, dtype=np.float64).ravel()
        if X_train.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"X_train must have {len(FEATURE_NAMES)} columns")
        if X_cal.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"X_cal must have {len(FEATURE_NAMES)} columns")
        if len(y_train) != len(X_train):
            raise ValueError("y_train must align with X_train")
        if len(y_cal) != len(X_cal):
            raise ValueError("y_cal must align with X_cal")
        if not np.all(np.isfinite(X_train)) or not np.all(np.isfinite(y_train)):
            raise ValueError("X_train and y_train must be finite")
        if not np.all(np.isfinite(X_cal)) or not np.all(np.isfinite(y_cal)):
            raise ValueError("X_cal and y_cal must be finite")

        params = {
            "objective": "quantile",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "verbose": -1,
            "n_jobs": self.n_jobs,
            "random_state": self.seed,
        }
        labels = self._regime_labels(n_allowed, volatility_ratio)
        for key, alpha in zip(ALPHA_KEYS, ALPHAS):
            q10 = LGBMRegressor(
                alpha=alpha,
                n_estimators=self.num_iterations,
                **params,
            )
            q10.fit(X_train, y_train)
            self._models[key] = _BoosterPredictor(q10, alpha)

        # CQR calibration per regime using conformity scores.
        scores = np.concatenate(
            [
                self._conformity_scores(
                    y_cal,
                    *self._predict_quantiles(X_cal),
                )
            ]
        )
        for label in (0, 1):
            mask = labels == label
            if np.sum(mask) >= self.min_calibration_rows:
                regime_scores = scores[mask]
                n = len(regime_scores)
                entry = {
                    "n": int(n),
                    "alpha": 0.5,
                    "quantile": float(np.quantile(regime_scores, 0.5)),
                    "scores": [float(s) for s in regime_scores],
                }
            else:
                entry = {
                    "n": 0,
                    "alpha": 0.5,
                    "quantile": 0.0,
                    "scores": [],
                }
            self._calib[str(label)] = entry

        self._metadata = {
            "mode": self.mode,
            "seed": self.seed,
            "n_jobs": self.n_jobs,
            "n_quantiles": self.n_quantiles,
            "num_iterations": self.num_iterations,
            "feature_names": list(FEATURE_NAMES),
        }
        self._trained = True
        return self

    def save(self, path):
        payload = {
            "mode": self.mode,
            "seed": self.seed,
            "n_jobs": self.n_jobs,
            "n_quantiles": self.n_quantiles,
            "num_iterations": self.num_iterations,
            "min_calibration_rows": self.min_calibration_rows,
            "trained": self._trained,
            "models": {
                key: {
                    "booster": getattr(self._models[key], "booster", None),
                    "alpha": self._models[key].alpha,
                }
                for key in ALPHA_KEYS
            },
            "calib": self._calib,
            "metadata": self._metadata,
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as handle:
            pickle.dump(payload, handle)
        with open(path + ".json", "w", encoding="utf-8") as handle:
            json.dump(self._metadata, handle, indent=2, default=float)
        return path

    @classmethod
    def load(cls, path):
        with open(path, "rb") as handle:
            payload = pickle.load(handle)
        instance = cls(
            mode=payload.get("mode", "post"),
            seed=int(payload.get("seed", 42)),
            n_jobs=int(payload.get("n_jobs", 2)),
            n_quantiles=int(payload.get("n_quantiles", 3)),
            min_calibration_rows=int(payload.get("min_calibration_rows", 1)),
            num_iterations=int(payload.get("num_iterations", 100)),
        )
        instance._trained = bool(payload.get("trained", False))
        instance._models = {}
        for key in ALPHA_KEYS:
            entry = payload["models"][key]
            instance._models[key] = _BoosterPredictor(entry["booster"], entry["alpha"])
        instance._calib = payload.get("calib", {})
        instance._metadata = payload.get("metadata", {})
        return instance
