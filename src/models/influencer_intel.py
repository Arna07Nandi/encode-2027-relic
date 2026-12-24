"""InfluencerIntelModel: LightGBM quantile models with Adaptive Split CQR."""

import json
import os
import pickle

import lightgbm as lgb
import numpy as np

from src.features.influencer_features import FEATURE_NAMES, INFLUENCER_INTEL_FEATURE_COUNT
from src.models.cqr import (
    COVERAGE_BAND,
    REGIME_NAMES,
    TARGET_COVERAGE,
    AdaptiveSplitCQR,
    enforce_non_crossing,
)

ALPHAS = (0.10, 0.50, 0.90)
ALPHA_KEYS = ("q10", "q50", "q90")
MODES = ("post", "plan")
DEFAULT_SEED = 42
DEFAULT_N_JOBS = 1
DEFAULT_N_ESTIMATORS = 250
LEARNING_RATE = 0.05
NUM_LEAVES = 31
MIN_CHILD_SAMPLES = 40
SUBSAMPLE = 0.8
COLSAMPLE_BYTREE = 0.8
TARGET_MIN_POSTS = 10
MIN_CALIBRATION_ROWS = 1


class FeatureShapeError(ValueError):
    """Raised when a feature matrix does not match the model expectation."""


def _lgb_params(alpha, seed, n_jobs, n_estimators):
    return {
        "objective": "quantile",
        "alpha": float(alpha),
        "n_estimators": int(n_estimators),
        "learning_rate": LEARNING_RATE,
        "num_leaves": NUM_LEAVES,
        "min_child_samples": MIN_CHILD_SAMPLES,
        "subsample": SUBSAMPLE,
        "subsample_freq": 1,
        "colsample_bytree": COLSAMPLE_BYTREE,
        "n_jobs": int(n_jobs),
        "random_state": int(seed),
        "verbosity": -1,
    }


def _as_matrix(X, n_expected=INFLUENCER_INTEL_FEATURE_COUNT, name="X"):
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got shape {matrix.shape}")
    if matrix.shape[1] != n_expected:
        raise FeatureShapeError(f"{name} must have {n_expected} columns, got {matrix.shape[1]}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def _as_1d(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numbers")
    return array


def _predict_quantiles(models, X):
    q10 = np.asarray(models["q10"].predict(X), dtype=np.float64).ravel()
    q50 = np.asarray(models["q50"].predict(X), dtype=np.float64).ravel()
    q90 = np.asarray(models["q90"].predict(X), dtype=np.float64).ravel()
    q10, q50, q90 = enforce_non_crossing(q10, q50, q90)
    return q10, q50, q90


class _BoosterPredictor:
    def __init__(self, booster):
        self.booster = booster

    def predict(self, X):
        return np.asarray(self.booster.predict(X), dtype=np.float64).ravel()


class InfluencerIntelModel:

    def __init__(
        self,
        mode="post",
        seed=DEFAULT_SEED,
        n_jobs=DEFAULT_N_JOBS,
        n_quantiles=3,
        min_calibration_rows=MIN_CALIBRATION_ROWS,
        n_estimators=DEFAULT_N_ESTIMATORS,
    ):
        if isinstance(mode, bool) or mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs < 1:
            raise ValueError(f"n_jobs must be an integer >= 1, got {n_jobs!r}")
        if isinstance(n_quantiles, bool) or not isinstance(n_quantiles, int) or n_quantiles != 3:
            raise ValueError(f"n_quantiles must be 3, got {n_quantiles!r}")
        if isinstance(min_calibration_rows, bool) or not isinstance(min_calibration_rows, int) or min_calibration_rows < 1:
            raise ValueError(f"min_calibration_rows must be >= 1, got {min_calibration_rows!r}")
        if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or n_estimators < 1:
            raise ValueError(f"n_estimators must be >= 1, got {n_estimators!r}")
        self.mode = mode
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.n_quantiles = int(n_quantiles)
        self.min_calibration_rows = int(min_calibration_rows)
        self.n_estimators = int(n_estimators)
        self._trained = False
        self._models = {}
        self._cqr = AdaptiveSplitCQR(target_coverage=TARGET_COVERAGE)
        self._metadata = {}

    def fit(self, X_train, y_train, X_cal, y_cal, n_allowed=None, volatility_ratio=None):
        X_train = _as_matrix(X_train, name="X_train")
        X_cal = _as_matrix(X_cal, name="X_cal")
        y_train = _as_1d(y_train, "y_train")
        y_cal = _as_1d(y_cal, "y_cal")
        if X_train.shape[0] != y_train.size:
            raise ValueError("X_train and y_train must have the same number of rows")
        if X_cal.shape[0] != y_cal.size:
            raise ValueError("X_cal and y_cal must have the same number of rows")
        if y_train.size < 1:
            raise ValueError("X_train must contain at least one row")
        if X_cal.shape[0] < self.min_calibration_rows:
            raise ValueError(
                "cal_df has fewer rows than min_calibration_rows "
                f"({X_cal.shape[0]} < {self.min_calibration_rows})"
            )
        n_cal = X_cal.shape[0]
        n_allowed = (
            np.zeros(n_cal, dtype=np.float64)
            if n_allowed is None
            else _as_1d(n_allowed, "n_allowed")
        )
        volatility_ratio = (
            np.zeros(n_cal, dtype=np.float64)
            if volatility_ratio is None
            else _as_1d(volatility_ratio, "volatility_ratio")
        )
        if n_allowed.size != n_cal or volatility_ratio.size != n_cal:
            raise ValueError("n_allowed and volatility_ratio must match X_cal rows")

        models = {}
        for key, alpha in zip(ALPHA_KEYS, ALPHAS):
            model = lgb.LGBMRegressor(
                **_lgb_params(alpha, self.seed, self.n_jobs, self.n_estimators)
            )
            model.fit(X_train, y_train)
            models[key] = model

        q10_cal, _, q90_cal = _predict_quantiles(models, X_cal)
        cqr = AdaptiveSplitCQR(target_coverage=TARGET_COVERAGE)
        cqr.fit(
            q10_cal, q90_cal, y_cal, n_allowed=n_allowed, volatility_ratio=volatility_ratio
        )

        self._models = models
        self._cqr = cqr
        self._trained = True
        fallback_correction = float(cqr.fallback.get("correction", 0.0))
        self._metadata = {
            "mode": self.mode,
            "seed": int(self.seed),
            "n_jobs": int(self.n_jobs),
            "n_quantiles": int(self.n_quantiles),
            "n_estimators": int(self.n_estimators),
            "alphas": list(ALPHAS),
            "feature_names": list(FEATURE_NAMES),
            "n_train_rows": int(X_train.shape[0]),
            "n_calib_rows": int(n_cal),
            "target_coverage": float(self._cqr.target_coverage),
            "coverage_band": list(COVERAGE_BAND),
            "regimes": {
                regime: {
                    "n": int(cqr.regimes.get(regime, {}).get("n_cal", 0)),
                    "correction": float(
                        cqr.regimes.get(regime, {}).get("correction", fallback_correction)
                    ),
                }
                for regime in REGIME_NAMES
            },
            "min_posts_for_usual_result": int(TARGET_MIN_POSTS),
            "model_params": {
                "n_estimators": int(self.n_estimators),
                "learning_rate": LEARNING_RATE,
                "num_leaves": NUM_LEAVES,
                "min_child_samples": MIN_CHILD_SAMPLES,
                "subsample": SUBSAMPLE,
                "colsample_bytree": COLSAMPLE_BYTREE,
                "n_jobs": int(self.n_jobs),
                "random_state": int(self.seed),
                "alphas": list(ALPHAS),
            },
        }
        return self

    def predict(self, X, n_allowed=None, volatility_ratio=None):
        """Return ``(y_pred, y_low, y_high)`` on the natural-log target scale."""
        self._ensure_trained()
        matrix = _as_matrix(X, name="X")
        q10, q50, q90 = _predict_quantiles(self._models, matrix)
        low, high = self._cqr.predict_interval(
            q10, q90, n_allowed=n_allowed, volatility_ratio=volatility_ratio
        )
        low, q50, high = enforce_non_crossing(low, q50, high)
        return q50, low, high

    @property
    def metadata(self):
        return self._metadata

    @property
    def calibration(self):
        return self._cqr.regimes

    def _ensure_trained(self):
        if not self._trained:
            raise RuntimeError("InfluencerIntelModel is not trained; call fit() first")

    @staticmethod
    def _paths(path):
        path = str(path)
        if path.endswith(".pkl"):
            return path, path[:-4] + ".json"
        if path.endswith(".json"):
            return path[:-5] + ".pkl", path
        return f"{path}.pkl", f"{path}.json"

    def save(self, path):
        if not self._trained:
            raise RuntimeError("Cannot save an untrained InfluencerIntelModel")
        model_path, meta_path = self._paths(path)
        for target_path in (model_path, meta_path):
            directory = os.path.dirname(os.path.abspath(target_path))
            if directory:
                os.makedirs(directory, exist_ok=True)
        payload = {
            "format_version": 2,
            "mode": self.mode,
            "seed": int(self.seed),
            "n_jobs": int(self.n_jobs),
            "n_quantiles": int(self.n_quantiles),
            "min_calibration_rows": int(self.min_calibration_rows),
            "n_estimators": int(self.n_estimators),
            "feature_names": list(FEATURE_NAMES),
            "models": {key: model.booster_ for key, model in self._models.items()},
            "cqr_state": self._cqr.to_state(),
            "metadata": self._metadata,
        }
        with open(model_path, "wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(self._metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return {"model_path": model_path, "metadata_path": meta_path}

    @classmethod
    def load(cls, path):
        model_path, meta_path = cls._paths(path)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {path}")
        with open(model_path, "rb") as handle:
            payload = pickle.load(handle)
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        else:
            metadata = payload.get("metadata", {})
        instance = cls(
            mode=payload.get("mode", "post"),
            seed=int(payload.get("seed", DEFAULT_SEED)),
            n_jobs=int(payload.get("n_jobs", DEFAULT_N_JOBS)),
            n_quantiles=int(payload.get("n_quantiles", 3)),
            min_calibration_rows=int(payload.get("min_calibration_rows", MIN_CALIBRATION_ROWS)),
            n_estimators=int(payload.get("n_estimators", DEFAULT_N_ESTIMATORS)),
        )
        instance._trained = True
        instance._models = {
            key: _BoosterPredictor(payload["models"][key]) for key in ALPHA_KEYS
        }
        instance._cqr = AdaptiveSplitCQR.from_state(payload["cqr_state"])
        instance._metadata = metadata or payload.get("metadata", {})
        return instance
