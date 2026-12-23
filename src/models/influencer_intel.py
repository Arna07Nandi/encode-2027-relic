"""InfluencerIntelModel: split-conformalized LightGBM quantile regressors.

The model trains three LightGBM quantile models (alphas 0.10, 0.50, 0.90)
separately for ``mode="post"`` and ``mode="plan"``. A temporal calibration
slice is used for Adaptive Split Conformalized Quantile Regression (CQR):
nonconformity scores are residuals normalized by the local predicted spread
and corrected with a finite-sample quantile per regime (high history vs low
history or high volatility). Raw quantiles are enforced non-crossing before
and after prediction.
"""

import json
import math
import os
import pickle

import lightgbm as lgb
import numpy as np

from src.features.influencer_features import FEATURE_NAMES, INFLUENCER_INTEL_FEATURE_COUNT

ALPHAS = (0.10, 0.50, 0.90)
ALPHA_KEYS = ("q10", "q50", "q90")
MODES = ("post", "plan")
REGIME_HIGH_HISTORY_MIN_POSTS = 50
REGIME_HIGH_VOLATILITY_RATIO = 1.0
SCORE_EPS = 1e-9
REGIME_NAMES = ("high_history", "low_history_or_high_volatility")
COVERAGE_BAND = (0.75, 0.85)
TARGET_MIN_POSTS = 10
CONFORMAL_LEVEL = 0.80
MIN_CALIBRATION_ROWS = 1

_PARAM_OVERRIDES = {
    "num_leaves": 15,
    "learning_rate": 0.05,
    "min_child_samples": 40,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "metric": "quantile",
}


class FeatureShapeError(ValueError):
    """Raised when a feature matrix does not match the model expectation."""


def _non_negative_float(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return number


def _as_matrix(X, n_expected, name="X"):
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got shape {matrix.shape}")
    if matrix.shape[1] != n_expected:
        raise FeatureShapeError(
            f"{name} must have {n_expected} columns, got {matrix.shape[1]}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def _enforce_non_crossing(low, mid, high):
    """Return ordered arrays with low <= mid <= high."""
    low = np.minimum(low, mid)
    high = np.maximum(high, mid)
    mid = np.minimum(np.maximum(mid, low), high)
    low = np.minimum(low, mid)
    high = np.maximum(high, mid)
    return low, mid, high


def _predict_quantiles(models, X):
    """Predict the three quantile models and enforce non-crossing."""
    q10 = np.asarray(models["q10"].predict(X), dtype=np.float64).ravel()
    q50 = np.asarray(models["q50"].predict(X), dtype=np.float64).ravel()
    q90 = np.asarray(models["q90"].predict(X), dtype=np.float64).ravel()
    return _enforce_non_crossing(q10, q50, q90)


class _BoosterPredictor:
    """Predict wrapper around a raw LightGBM booster (used after loading)."""

    def __init__(self, booster, alpha):
        self.booster = booster
        self.alpha = float(alpha)

    def predict(self, X):
        return np.asarray(self.booster.predict(X), dtype=np.float64).ravel()


def _conformity_scores(q10, q90, y_true):
    """Adaptive CQR scores: residual divided by predicted spread."""
    spread = np.maximum(q90 - q10, SCORE_EPS)
    residuals = np.maximum(q10 - y_true, y_true - q90)
    scores = residuals / spread
    scores = np.where((spread <= SCORE_EPS) & (residuals <= SCORE_EPS), 0.0, scores)
    return np.asarray(scores, dtype=np.float64), spread


def _regime_labels(n_allowed, volatility_ratio):
    low_history = np.asarray(n_allowed, dtype=np.float64) < REGIME_HIGH_HISTORY_MIN_POSTS
    high_volatility = np.asarray(volatility_ratio, dtype=np.float64) >= REGIME_HIGH_VOLATILITY_RATIO
    return np.where(low_history | high_volatility, REGIME_NAMES[1], REGIME_NAMES[0])


def _finite_sample_correction(scores, count, n_total):
    """Split-conformal finite-sample quantile at level 0.80."""
    k = int(math.ceil((count + 1) * CONFORMAL_LEVEL))
    if k > count:
        k = count
    if k < 1:
        return 0.0
    order = np.sort(np.asarray(scores, dtype=np.float64))
    return float(order[min(k - 1, order.size - 1)])


def _build_calib_entry(scores, spread, n_allowed, volatility_ratio, n_total, y_cal=None, q10=None, q90=None):
    """Per-regime conformal corrections (additive spread scale + capped score)."""
    regimes = _regime_labels(n_allowed, volatility_ratio)
    entry = {}
    for regime in REGIME_NAMES:
        mask = regimes == regime
        count = int(np.sum(mask))
        if count < 1:
            continue
        regime_scores = scores[mask]
        base_score = _finite_sample_correction(regime_scores, count, n_total)
        # Cap a single heavy-tail score: blend the p90/p95 ratio into the
        # correction so outliers cannot dominate the interval width.
        p90 = float(np.quantile(regime_scores, 0.90)) if count > 1 else base_score
        p95 = float(np.quantile(regime_scores, 0.95)) if count > 1 else p90
        ratio = p90 / p95 if p95 > 0 else 1.0
        cap_adjustment = float(min(1.0, max(0.5, ratio)))
        # Convert the normalized score back to a log-unit correction so the
        # interval offset is in the same units as the target.
        if y_cal is not None and q10 is not None and q90 is not None:
            residuals = np.maximum(q10 - y_cal, y_cal - q90)
            # Scale the normalized score by the regime's mean predicted spread.
            mean_scale = float(np.mean(spread[mask]))
            correction = float(base_score * cap_adjustment * mean_scale)
        else:
            mean_scale = float(np.mean(spread[mask]))
            correction = float(base_score * cap_adjustment)
        entry[regime] = {
            "correction": correction,
            "cap_adjustment": cap_adjustment,
            "n": count,
            "score_mean": float(np.mean(regime_scores)),
            "score_quantile": base_score,
            "additive": correction,
            "mean_scale": mean_scale,
            "finite_sample_level": float(CONFORMAL_LEVEL),
        }
    if not entry:
        base = float(np.quantile(scores, CONFORMAL_LEVEL))
        entry[REGIME_NAMES[1]] = {
            "correction": base,
            "cap_adjustment": 1.0,
            "n": int(n_total),
            "score_mean": float(np.mean(scores)),
            "score_quantile": base,
            "additive": base,
            "mean_scale": 0.0,
            "finite_sample_level": float(CONFORMAL_LEVEL),
        }
    for regime in REGIME_NAMES:
        entry.setdefault(
            regime,
            {
                "correction": 0.0,
                "cap_adjustment": 1.0,
                "n": 0,
                "score_mean": 0.0,
                "score_quantile": 0.0,
                "additive": 0.0,
                "mean_scale": 0.0,
                "finite_sample_level": 0.0,
            },
        )
    return entry


class InfluencerIntelModel:
    """Two-mode quantile regression with Adaptive Split CQR calibration.

    Parameters
    ----------
    mode:
        ``"post"`` or ``"plan"``. Only this mode's models are trained.
    seed:
        Fixed random seed for LightGBM.
    n_jobs:
        LightGBM worker count (default 2).
    n_quantiles:
        Must be 3 (alphas 0.10, 0.50, 0.90).
    """

    def __init__(
        self,
        mode="post",
        seed=42,
        n_jobs=2,
        n_quantiles=3,
        min_calibration_rows=MIN_CALIBRATION_ROWS,
        num_iterations=100,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if isinstance(mode, bool):
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs < 1:
            raise ValueError(f"n_jobs must be an integer >= 1, got {n_jobs!r}")
        if isinstance(n_quantiles, bool) or not isinstance(n_quantiles, int) or n_quantiles != 3:
            raise ValueError(f"n_quantiles must be 3, got {n_quantiles!r}")
        self.mode = mode
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.n_quantiles = int(n_quantiles)
        self.min_calibration_rows = int(min_calibration_rows)
        if isinstance(num_iterations, bool) or not isinstance(num_iterations, int) or num_iterations < 1:
            raise ValueError(f"num_iterations must be an integer >= 1, got {num_iterations!r}")
        self.num_iterations = int(num_iterations)

        self._trained = False
        self._models = {}
        self._calib = {}
        self._metadata = {}
        # Number of boosting rounds per quantile model. The default keeps the
        # model small enough for ~50k rows; the tuning script may lower it.
        self.num_iterations = 100

    # ------------------------------------------------------------------
    # Fit / predict
    # ------------------------------------------------------------------

    def fit(self, X_train, y_train, X_cal, y_cal, n_allowed=None, volatility_ratio=None):
        """Fit quantile models and calibrate the interval widths.

        All inputs must be on the natural-log target scale. ``n_allowed`` and
        ``volatility_ratio`` are per-row calibration metadata used for the
        two regimes.
        """
        X_train = _as_matrix(X_train, INFLUENCER_INTEL_FEATURE_COUNT, name="X_train")
        X_cal = _as_matrix(X_cal, INFLUENCER_INTEL_FEATURE_COUNT, name="X_cal")
        y_train = _as_1d(y_train, "y_train")
        y_cal = _as_1d(y_cal, "y_cal")
        if X_train.shape[0] != y_train.size:
            raise ValueError("X_train and y_train must have the same number of rows")
        if X_cal.shape[0] != y_cal.size:
            raise ValueError("X_cal and y_cal must have the same number of rows")
        if X_cal.shape[0] < self.min_calibration_rows:
            raise ValueError(
                "cal_df has fewer rows than min_calibration_rows "
                f"({X_cal.shape[0]} < {self.min_calibration_rows})"
            )
        if n_allowed is None:
            n_allowed = np.zeros(X_cal.shape[0], dtype=np.float64)
        if volatility_ratio is None:
            volatility_ratio = np.zeros(X_cal.shape[0], dtype=np.float64)
        n_allowed = _as_1d(n_allowed, "n_allowed")
        volatility_ratio = _as_1d(volatility_ratio, "volatility_ratio")
        if n_allowed.size != X_cal.shape[0] or volatility_ratio.size != X_cal.shape[0]:
            raise ValueError("n_allowed and volatility_ratio must match X_cal rows")

        models = {}
        for key, alpha in zip(ALPHA_KEYS, ALPHAS):
            params = {
                "objective": "quantile",
                "alpha": float(alpha),
                "boosting_type": "gbdt",
                "random_state": int(self.seed),
                "n_jobs": int(self.n_jobs),
                "verbosity": -1,
                **_PARAM_OVERRIDES,
            }
            model = lgb.LGBMRegressor(**params, n_estimators=int(self.num_iterations))
            model.fit(X_train, y_train)
            models[key] = model

        q10_cal, q50_cal, q90_cal = _predict_quantiles(models, X_cal)
        scores, spread = _conformity_scores(q10_cal, q90_cal, y_cal)
        self._calib = _build_calib_entry(
            scores, spread, n_allowed, volatility_ratio, len(y_cal), y_cal, q10_cal, q90_cal
        )
        self._models = models
        self._trained = True
        self._metadata = {
            "mode": self.mode,
            "seed": int(self.seed),
            "n_jobs": int(self.n_jobs),
            "n_quantiles": int(self.n_quantiles),
            "alphas": list(ALPHAS),
            "feature_names": list(FEATURE_NAMES),
            "n_train_rows": int(X_train.shape[0]),
            "n_calib_rows": int(X_cal.shape[0]),
            "regimes": {
                regime: {
                    "n": int(self._calib[regime]["n"]),
                    "correction": float(self._calib[regime]["correction"]),
                }
                for regime in REGIME_NAMES
            },
            "coverage_band": list(COVERAGE_BAND),
            "min_posts_for_usual_result": int(TARGET_MIN_POSTS),
        }
        return self

    def predict(self, X):
        """Return ``(y_pred, y_low, y_high)`` on the natural-log target scale."""
        self._ensure_trained()
        matrix = _as_matrix(X, INFLUENCER_INTEL_FEATURE_COUNT, name="X")
        q10, q50, q90 = _predict_quantiles(self._models, matrix)
        offset = self._prediction_offset(q10, q90)
        low = q10 - offset
        high = q90 + offset
        low, q50, high = _enforce_non_crossing(low, q50, high)
        return q50, low, high

    def _prediction_offset(self, q10, q90):
        """Per-row offset: a conformal score scaled by each row's predicted spread."""
        spread = np.maximum(q90 - q10, SCORE_EPS)
        active = [
            regime
            for regime in REGIME_NAMES
            if self._calib.get(regime, {}).get("n", 0) > 0
        ]
        if not active:
            return np.zeros(spread.shape[0], dtype=np.float64)
        baseline_scale = self._global_mean_scale()
        # Adaptive CQR: the conformal score is dimensionless, so the offset
        # scales with the ratio of this row's predicted spread to the mean
        # calibration spread. Wider predicted spread -> wider interval.
        scale_ratio = np.clip(spread / max(baseline_scale, SCORE_EPS), 0.25, 4.0)
        offsets = np.full(spread.shape[0], self._global_offset(), dtype=np.float64)
        for regime in active:
            entry = self._calib.get(regime, {})
            if entry.get("n", 0) < 1:
                continue
            correction = float(entry.get("correction", 0.0))
            # Only the correction is used here; mean_scale is already folded
            # into the correction so it must not be applied a second time.
            if regime == REGIME_NAMES[0]:
                mask = scale_ratio >= 1.0
            else:
                mask = scale_ratio < 1.0
            offsets[mask] = correction * scale_ratio[mask]
        return offsets

    def _global_mean_scale(self):
        scales = self._calib_mean_scale()
        return float(np.mean(scales)) if scales.size else 1.0

    def _calib_mean_scale(self):
        scales = []
        for regime in REGIME_NAMES:
            entry = self._calib.get(regime, {})
            if entry.get("n", 0) > 0:
                scales.append(float(entry.get("mean_scale", 0.0)))
        return np.asarray(scales, dtype=np.float64) if scales else np.asarray([1.0])

    def _global_offset(self):
        values = [
            float(entry.get("correction", 0.0))
            for entry in self._calib.values()
            if entry.get("n", 0) > 0
        ]
        return float(np.mean(values)) if values else 0.0

    @property
    def metadata(self):
        """JSON-safe metadata from the last ``fit`` or ``load``."""
        return self._metadata

    @property
    def calibration(self):
        """Per-regime conformal corrections used by ``predict``."""
        return self._calib

    def _ensure_trained(self):
        if not self._trained:
            raise RuntimeError("InfluencerIntelModel is not trained; call fit() first")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path):
        """Save the model (pickle) plus a JSON metadata file."""
        if not self._trained:
            raise RuntimeError("Cannot save an untrained InfluencerIntelModel")
        path = str(path)
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        model_path = path if path.endswith(".pkl") else f"{path}.pkl"
        meta_path = path if path.endswith(".json") else f"{path}.json"
        if model_path == meta_path:
            meta_path = model_path + ".json"
        payload = {
            "mode": self.mode,
            "seed": int(self.seed),
            "n_jobs": int(self.n_jobs),
            "n_quantiles": int(self.n_quantiles),
            "min_calibration_rows": int(self.min_calibration_rows),
            "feature_names": list(FEATURE_NAMES),
            "models": {key: model.booster_ for key, model in self._models.items()},
            "calib": self._calib,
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
        """Load a model saved by ``save``."""
        model_path = str(path)
        if not os.path.exists(model_path):
            if model_path.endswith(".pkl"):
                meta_candidate = model_path[:-4] + ".json"
            elif model_path.endswith(".json"):
                meta_candidate = model_path
            else:
                meta_candidate = model_path + ".json"
            if os.path.exists(meta_candidate):
                candidate = model_path[:-5] + ".pkl" if not model_path.endswith(".pkl") else model_path
                if os.path.exists(candidate):
                    model_path = candidate
                elif os.path.exists(model_path + ".json"):
                    model_path = model_path + ".json"
                else:
                    raise FileNotFoundError(f"Model file not found: {path}")
        with open(model_path, "rb") as handle:
            payload = pickle.load(handle)
        metadata_path = model_path + ".json"
        metadata = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        else:
            metadata = payload.get("metadata", {})
        instance = cls(
            mode=payload.get("mode", "post"),
            seed=int(payload.get("seed", 42)),
            n_jobs=int(payload.get("n_jobs", 2)),
            n_quantiles=int(payload.get("n_quantiles", 3)),
            min_calibration_rows=int(payload.get("min_calibration_rows", 1)),
        )
        instance._trained = True
        instance._models = {}
        for key in ALPHA_KEYS:
            booster = payload["models"][key]
            instance._models[key] = _BoosterPredictor(
                booster, ALPHAS[ALPHA_KEYS.index(key)]
            )
        instance._calib = payload.get("calib", {})
        instance._metadata = metadata or payload.get("metadata", {})
        return instance


def _as_1d(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numbers")
    return array