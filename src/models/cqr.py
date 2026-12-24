"""Adaptive Split Conformalized Quantile Regression (CQR) calibrator.

The calibrator works on residual quantiles directly. For each calibration row
``i`` the nonconformity score is::

    score_i = max(q_low_i - y_i, y_i - q_high_i) >= 0

The score is the amount by which the raw quantile interval misses the truth
(0 when the truth is already inside the interval). For each regime
(``high_history`` vs ``low_history_or_high_volatility``) the calibrator stores
the finite-sample split-conformal quantile at level
``(1 - alpha) * (1 + 1 / n_cal)`` (with ``alpha = 1 - target_coverage``).
Prediction widens the raw interval by that quantile and enforces non-crossing
intervals. State is a plain JSON-serializable dict.
"""

import json
import math
from collections.abc import Mapping

import numpy as np

TARGET_COVERAGE = 0.80
ALPHA = 1.0 - TARGET_COVERAGE
REGIME_NAMES = ("high_history", "low_history_or_high_volatility")
HIGH_HISTORY_MIN_POSTS = 50
HIGH_VOLATILITY_RATIO = 1.0
COVERAGE_BAND = (0.75, 0.85)
FINITE_SAMPLE_RULE = "(1 - alpha) * (1 + 1 / n_cal)"


def _as_1d(values, name):
    array = np.asarray(values, dtype=np.float64).ravel()
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numbers")
    return array


def enforce_non_crossing(low, mid, high):
    """Return ordered arrays with ``low <= mid <= high`` for every row."""
    low = np.asarray(low, dtype=np.float64)
    mid = np.asarray(mid, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    low = np.minimum(low, mid)
    high = np.maximum(high, mid)
    low = np.minimum(low, high)
    return low, mid, high


def regime_labels(n_allowed, volatility_ratio):
    """Classify rows into the two calibration regimes."""
    n_allowed = np.asarray(n_allowed, dtype=np.float64).ravel()
    volatility_ratio = np.asarray(volatility_ratio, dtype=np.float64).ravel()
    if n_allowed.size != volatility_ratio.size:
        raise ValueError("n_allowed and volatility_ratio must have the same length")
    low_history = n_allowed < HIGH_HISTORY_MIN_POSTS
    high_volatility = volatility_ratio >= HIGH_VOLATILITY_RATIO
    return np.where(low_history | high_volatility, REGIME_NAMES[1], REGIME_NAMES[0])


def finite_sample_quantile(scores, target_coverage=TARGET_COVERAGE):
    """Finite-sample conformal quantile at ``(1 - alpha) * (1 + 1 / n)``."""
    if isinstance(target_coverage, bool) or not isinstance(target_coverage, (int, float)):
        raise ValueError(f"target_coverage must be numeric, got {target_coverage!r}")
    coverage = float(target_coverage)
    if not 0.0 < coverage < 1.0:
        raise ValueError(f"target_coverage must be in (0, 1), got {target_coverage!r}")
    ordered = np.sort(_as_1d(scores, "scores"))
    count = ordered.size
    if count == 0:
        raise ValueError("scores must not be empty")
    level = min(1.0, coverage * (1.0 + 1.0 / count))
    rank = int(math.ceil(level * count))
    rank = min(max(rank, 1), count)
    return float(ordered[rank - 1])


def conformity_scores(q_low, q_high, y_true):
    """Residual-based CQR score ``max(q_low - y, y - q_high)`` clamped at 0."""
    q_low = _as_1d(q_low, "q_low")
    q_high = _as_1d(q_high, "q_high")
    y_true = _as_1d(y_true, "y_true")
    if not (q_low.size == q_high.size == y_true.size):
        raise ValueError("q_low, q_high and y_true must have the same length")
    base_low = np.minimum(q_low, q_high)
    base_high = np.maximum(q_low, q_high)
    scores = np.maximum(base_low - y_true, y_true - base_high)
    return np.maximum(scores, 0.0)


class AdaptiveSplitCQR:
    """Two-regime Adaptive Split CQR calibrator with JSON-serializable state."""

    def __init__(self, target_coverage=TARGET_COVERAGE):
        if isinstance(target_coverage, bool) or not isinstance(target_coverage, (int, float)):
            raise ValueError(f"target_coverage must be numeric, got {target_coverage!r}")
        coverage = float(target_coverage)
        if not 0.0 < coverage < 1.0:
            raise ValueError(f"target_coverage must be in (0, 1), got {target_coverage!r}")
        self.target_coverage = coverage
        self.state = self._empty_state(coverage)

    @staticmethod
    def _empty_state(coverage):
        return {
            "target_coverage": float(coverage),
            "alpha": float(1.0 - coverage),
            "finite_sample_rule": FINITE_SAMPLE_RULE,
            "regimes": {},
            "fallback": {"n_cal": 0, "correction": 0.0, "score_quantile": 0.0},
            "spread_threshold": 0.0,
        }

    @property
    def regimes(self):
        return self.state.get("regimes", {})

    @property
    def fallback(self):
        return self.state.get("fallback", {})

    def fit(self, q_low, q_high, y_true, n_allowed=None, volatility_ratio=None):
        """Calibrate residual quantiles per regime on a calibration split."""
        q_low = _as_1d(q_low, "q_low")
        q_high = _as_1d(q_high, "q_high")
        y_true = _as_1d(y_true, "y_true")
        if not (q_low.size == q_high.size == y_true.size):
            raise ValueError("q_low, q_high and y_true must have the same length")
        count = int(y_true.size)
        if count < 1:
            raise ValueError("Calibration requires at least one row")
        if n_allowed is None:
            n_allowed = np.zeros(count, dtype=np.float64)
        else:
            n_allowed = _as_1d(n_allowed, "n_allowed")
        if volatility_ratio is None:
            volatility_ratio = np.zeros(count, dtype=np.float64)
        else:
            volatility_ratio = _as_1d(volatility_ratio, "volatility_ratio")
        if n_allowed.size != count or volatility_ratio.size != count:
            raise ValueError("n_allowed and volatility_ratio must match y_true rows")

        base_low = np.minimum(q_low, q_high)
        base_high = np.maximum(q_low, q_high)
        scores = conformity_scores(base_low, base_high, y_true)
        labels = regime_labels(n_allowed, volatility_ratio)
        spread = base_high - base_low

        regimes = {}
        for regime in REGIME_NAMES:
            mask = labels == regime
            regime_count = int(np.count_nonzero(mask))
            if regime_count < 1:
                continue
            correction = finite_sample_quantile(scores[mask], self.target_coverage)
            regimes[regime] = {
                "n_cal": regime_count,
                "correction": float(correction),
                "score_quantile": float(correction),
                "alpha": float(1.0 - self.target_coverage),
                "finite_sample_level": float(
                    min(1.0, self.target_coverage * (1.0 + 1.0 / regime_count))
                ),
                "median_spread": float(np.median(spread[mask])),
            }

        fallback_correction = finite_sample_quantile(scores, self.target_coverage)
        self.state = {
            "target_coverage": float(self.target_coverage),
            "alpha": float(1.0 - self.target_coverage),
            "finite_sample_rule": FINITE_SAMPLE_RULE,
            "regimes": regimes,
            "fallback": {
                "n_cal": count,
                "correction": float(fallback_correction),
                "score_quantile": float(fallback_correction),
                "finite_sample_level": float(
                    min(1.0, self.target_coverage * (1.0 + 1.0 / count))
                ),
            },
            "spread_threshold": float(np.median(spread)) if spread.size else 0.0,
        }
        return self

    def predict_interval(self, q_low, q_high, n_allowed=None, volatility_ratio=None):
        """Widen ``[q_low, q_high]`` by the calibrated regime correction."""
        q_low = _as_1d(q_low, "q_low")
        q_high = _as_1d(q_high, "q_high")
        if q_low.size != q_high.size:
            raise ValueError("q_low and q_high must have the same length")
        count = int(q_low.size)
        base_low = np.minimum(q_low, q_high)
        base_high = np.maximum(q_low, q_high)
        if count == 0:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty

        if n_allowed is not None or volatility_ratio is not None:
            n_allowed = (
                np.zeros(count, dtype=np.float64)
                if n_allowed is None
                else _as_1d(n_allowed, "n_allowed")
            )
            volatility_ratio = (
                np.zeros(count, dtype=np.float64)
                if volatility_ratio is None
                else _as_1d(volatility_ratio, "volatility_ratio")
            )
            if n_allowed.size != count or volatility_ratio.size != count:
                raise ValueError("n_allowed and volatility_ratio must match q_low rows")
            labels = regime_labels(n_allowed, volatility_ratio)
        else:
            spread = base_high - base_low
            threshold = float(self.state.get("spread_threshold", 0.0))
            labels = np.where(spread >= threshold, REGIME_NAMES[0], REGIME_NAMES[1])

        fallback = float(self.state.get("fallback", {}).get("correction", 0.0))
        corrections = np.full(count, fallback, dtype=np.float64)
        for regime, entry in self.regimes.items():
            corrections[labels == regime] = float(entry.get("correction", fallback))
        corrections = np.maximum(corrections, 0.0)

        low = np.minimum(base_low - corrections, base_high + corrections)
        high = np.maximum(base_low - corrections, base_high + corrections)
        return low, high

    def to_state(self):
        """Return a deep, JSON-serializable copy of the calibrated state."""
        return json.loads(json.dumps(self.state))

    @classmethod
    def from_state(cls, state):
        """Rebuild a calibrator from state returned by ``to_state``."""
        if not isinstance(state, Mapping):
            raise ValueError("state must be a mapping")
        instance = cls(float(state.get("target_coverage", TARGET_COVERAGE)))
        instance.state = json.loads(json.dumps(dict(state)))
        return instance
