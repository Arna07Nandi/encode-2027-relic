"""Leak-free feature extraction for Influencer Intel (EnCode 2027).

Invariants enforced here (see AGENTS.md):
- Channel snapshot statistics (``subscriber_count``, ``subscriber_band``,
  ``video_count``) are never read or emitted as features.
- For a prediction date ``t``, creator history features may only read posts
  of that creator with ``published_at <= t - 7 days`` (and strictly before
  ``t``). Cadence/recency timestamps use posts strictly before ``t`` and never
  read views of posts inside the 7-day lag window. No post at or after ``t``
  is used by any feature or by the target.
- ``mode="post"`` uses the target post's duration, publish time, caption,
  tags and description plus an optional TF-IDF + SVD text representation
  fitted strictly on training posts.
- ``mode="plan"`` zeroes every post-specific column; it ignores future
  captions, durations, tags and future upload schedules.
- ``max_history_posts`` caps the prior-post window used by history and
  cadence features (``None`` = full allowed history). The Appendix rule is
  always applied separately: ``usual_result`` is the median of the latest 10
  allowed posts and targets exist only when at least 10 allowed priors exist.
- All log transforms use the natural logarithm (``np.log``).
"""

import bisect
import json
import math
import re
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.prepare_splits import (
    DEFAULT_LAG_DAYS,
    DEFAULT_WINDOW,
    SHORTS_MAX_SECONDS,
    parse_dt,
    parse_duration_seconds,
)

LAG_DAYS = DEFAULT_LAG_DAYS
USUAL_WINDOW = DEFAULT_WINDOW
ROLLING_WINDOWS = (3, 5, 10, 20)
ROLLING_STATS = ("mean", "std", "iqr", "min", "max")
RECENT_MOMENTUM_WINDOW = 3
RECENT_LONG_WINDOW = 10
TREND_WINDOW = 20
VOLATILITY_SHORT_WINDOW = 5
VOLATILITY_LONG_WINDOW = 20
VOLATILITY_LIMIT = 10.0
EPS = 1e-6
TEXT_SVD_DIM = 16
TFIDF_MAX_FEATURES = 3000
TFIDF_NGRAM_RANGE = (1, 2)
TEXT_RANDOM_STATE = 42
HASHTAG_RE = re.compile(r"#(\w+)", re.UNICODE)


# ---------------------------------------------------------------------------
# Feature schema
# ---------------------------------------------------------------------------

SHARED_FEATURES = [
    *[f"lift_{stat}_w{window}" for window in ROLLING_WINDOWS for stat in ROLLING_STATS],
    "momentum_3_minus_10",
    "log_view_trend_slope",
    "frac_above_usual",
    "volatility_ratio",
    "days_since_prev_post",
    "posts_last_7d",
    "posts_last_28d",
    "posts_last_90d",
    "median_inter_post_gap_days",
    "history_post_count",
    "history_span_days",
    "hist_shorts_share",
    "hist_median_log_duration",
    "hist_shorts_lift",
    "hist_long_lift",
    "hist_format_lift_gap",
]

POST_ONLY_BASE_FEATURES = [
    "duration_sec",
    "log_duration",
    "is_short",
    "matches_dominant_format",
    "format_specific_prior_lift",
    "dow_sin",
    "dow_cos",
    "hour_sin",
    "hour_cos",
    "days_since_last_same_format",
    "title_char_len",
    "title_word_count",
    "title_uppercase_ratio",
    "title_digit_count",
    "title_has_question",
    "title_has_exclamation",
    "tag_count",
    "title_non_ascii_count",
    "desc_char_len",
]

TEXT_SVD_FEATURES = [f"text_svd_{index:02d}" for index in range(TEXT_SVD_DIM)]

BASE_FEATURE_NAMES = SHARED_FEATURES + POST_ONLY_BASE_FEATURES
POST_ONLY_FEATURES = POST_ONLY_BASE_FEATURES + TEXT_SVD_FEATURES
FEATURE_NAMES = BASE_FEATURE_NAMES + TEXT_SVD_FEATURES
INFLUENCER_INTEL_FEATURE_COUNT = len(FEATURE_NAMES)

_POST_ONLY_BASE_INDEX = {name: i for i, name in enumerate(BASE_FEATURE_NAMES)}


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def normalize_tags(tags):
    """Return trimmed tag strings from CSV/list tag representations."""
    if tags is None:
        return []
    if isinstance(tags, (list, tuple)):
        return [str(item).strip() for item in tags if str(item).strip()]
    text = str(tags).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            loaded = json.loads(text)
        except (TypeError, ValueError):
            loaded = None
        if isinstance(loaded, list):
            return [str(item).strip() for item in loaded if str(item).strip()]
    return [part.strip() for part in re.split(r"[|,]", text) if part.strip()]


def tags_text(tags):
    return " ".join(normalize_tags(tags))


def post_text(row):
    """Text representation for TF-IDF: title + tags."""
    return f"{str(row.get('title') or '')} {tags_text(row.get('tags'))}".strip()


def build_texts(rows):
    return [post_text(row) for row in rows]


class InfluencerTextVectorizer:
    """TF-IDF (unigrams+bigrams, max 3000 features) + TruncatedSVD (16 dims).

    ``fit`` must receive strictly training posts. Calibration and test rows
    are transformed with the fitted vocabulary and SVD basis, so no
    validation/test text leaks into the representation.
    """

    def __init__(
        self,
        max_features=TFIDF_MAX_FEATURES,
        n_components=TEXT_SVD_DIM,
        ngram_range=TFIDF_NGRAM_RANGE,
        random_state=TEXT_RANDOM_STATE,
    ):
        if isinstance(max_features, bool) or not isinstance(max_features, int) or max_features < 1:
            raise ValueError(f"max_features must be an integer >= 1, got {max_features!r}")
        if isinstance(n_components, bool) or not isinstance(n_components, int) or n_components < 1:
            raise ValueError(f"n_components must be an integer >= 1, got {n_components!r}")
        if isinstance(random_state, bool) or not isinstance(random_state, int):
            raise ValueError(f"random_state must be an integer, got {random_state!r}")
        self.max_features = max_features
        self.n_components = n_components
        self.ngram_range = tuple(ngram_range)
        self.random_state = random_state
        self._fitted = False

    def fit(self, texts):
        texts = [str(text) for text in texts]
        if not texts:
            raise ValueError("InfluencerTextVectorizer.fit requires at least one text")
        self.vectorizer_ = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            lowercase=True,
            sublinear_tf=True,
        )
        matrix = self.vectorizer_.fit_transform(texts)
        self.n_features_in_ = int(matrix.shape[1])
        if self.n_features_in_ > self.n_components:
            self.svd_ = TruncatedSVD(
                n_components=self.n_components, random_state=self.random_state
            )
            self.svd_.fit(matrix)
        else:
            self.svd_ = None
        self._fitted = True
        return self

    def transform(self, texts):
        if not self._fitted:
            raise ValueError("InfluencerTextVectorizer is not fitted")
        texts = [str(text) for text in texts]
        result = np.zeros((len(texts), self.n_components), dtype=np.float64)
        if not texts:
            return result
        matrix = self.vectorizer_.transform(texts)
        if self.svd_ is not None:
            return np.asarray(self.svd_.transform(matrix), dtype=np.float64)
        dense = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
        width = min(dense.shape[1], self.n_components)
        result[:, :width] = dense[:, :width]
        return result

    def fit_transform(self, texts):
        self.fit(texts)
        return self.transform(texts)


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------


def _coerce_dt(value):
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    dt = parse_dt(value)
    if dt is None:
        raise ValueError(f"Invalid datetime value: {value!r}")
    return dt


def _format_utc(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _non_negative_float(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return number


def _duration_seconds(value):
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Invalid duration value: {value!r}")
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"Invalid duration value: {value!r}")
        return number
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        number = None
    if number is not None:
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"Invalid duration value: {value!r}")
        return number
    return parse_duration_seconds(text)


def _validate_max_history(max_history_posts):
    if max_history_posts is None:
        return None
    if (
        isinstance(max_history_posts, bool)
        or not isinstance(max_history_posts, int)
        or max_history_posts < 1
    ):
        raise ValueError(
            "max_history_posts must be None or an integer >= 1, "
            f"got {max_history_posts!r}"
        )
    return max_history_posts


def _validate_mode(mode):
    if mode not in ("post", "plan"):
        raise ValueError(f"mode must be 'post' or 'plan', got {mode!r}")
    return mode


# ---------------------------------------------------------------------------
# History index
# ---------------------------------------------------------------------------


def _group_by_creator(rows):
    grouped = {}
    for index, row in enumerate(rows):
        cid = str(row["channel_id"]).strip()
        grouped.setdefault(cid, []).append(row)
    return grouped


def _build_history_index(history_by_creator, fallback_rows):
    """Pre-sort each creator's posts and precompute numeric arrays.

    ``history_by_creator`` maps creator id -> list of post mappings. When
    ``None``, ``fallback_rows`` is grouped by ``channel_id``. Timestamps are
    seconds since the epoch so slicing stays exact.
    """
    grouped = {}
    if history_by_creator is None:
        for index, row in enumerate(fallback_rows):
            if not isinstance(row, Mapping):
                raise ValueError("History row must be a mapping")
            if "channel_id" not in row or "published_at" not in row:
                raise ValueError("History row must contain 'channel_id' and 'published_at'")
            cid = str(row["channel_id"]).strip()
            if not cid:
                raise ValueError("History row has an empty channel_id")
            grouped.setdefault(cid, []).append((index, row))
    else:
        if isinstance(history_by_creator, (list, tuple)):
            history_by_creator = _group_by_creator(history_by_creator)
        if not isinstance(history_by_creator, Mapping):
            raise ValueError("history_by_creator must be a mapping or None")
        for raw_cid, posts in history_by_creator.items():
            cid = str(raw_cid).strip()
            if not cid:
                raise ValueError("history_by_creator has an empty creator id")
            if isinstance(posts, (str, bytes)):
                raise ValueError(f"Posts for creator {cid} must be a sequence")
            grouped[cid] = list(enumerate(posts))

    index = {}
    for cid, items in grouped.items():
        prepared = []
        for order, (row_index, row) in enumerate(items):
            if not isinstance(row, Mapping):
                raise ValueError(f"Post for creator {cid} must be a mapping")
            if "published_at" not in row:
                raise ValueError(f"Post for creator {cid} is missing 'published_at'")
            dt = _coerce_dt(row["published_at"])
            if "view_count" not in row:
                raise ValueError(f"Post for creator {cid} is missing 'view_count'")
            views = _non_negative_float(row["view_count"], "view_count")
            duration = _duration_seconds(row.get("duration"))
            if duration is None:
                fmt = -1
                log_duration = float("nan")
            else:
                fmt = 1 if duration <= SHORTS_MAX_SECONDS else 0
                log_duration = float(np.log1p(duration))
            prepared.append(
                (
                    dt.timestamp(),
                    row_index,
                    order,
                    views,
                    float(np.log(views + 1.0)),
                    fmt,
                    log_duration,
                )
            )
        prepared.sort(key=lambda item: (item[0], item[1], item[2]))
        index[cid] = {
            "secs": np.asarray([item[0] for item in prepared], dtype=np.float64),
            "views": np.asarray([item[3] for item in prepared], dtype=np.float64),
            "log_views": np.asarray([item[4] for item in prepared], dtype=np.float64),
            "formats": np.asarray([item[5] for item in prepared], dtype=np.int8),
            "log_durs": np.asarray([item[6] for item in prepared], dtype=np.float64),
        }
    return index


# ---------------------------------------------------------------------------
# History features
# ---------------------------------------------------------------------------


def _quantile_sorted(sorted_values, q):
    """Linear-interpolated quantile of an already sorted array."""
    if sorted_values.size == 0:
        return 0.0
    if sorted_values.size == 1:
        return float(sorted_values[0])
    position = float(q) * (sorted_values.size - 1)
    lower = int(np.floor(position))
    upper = min(lower + 1, sorted_values.size - 1)
    fraction = position - lower
    return float(
        sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction
    )


def _rolling_stats(values, window):
    """Rolling log-view distribution stats for the last ``window`` allowed posts.

    The tail is sorted once; mean/std/min/max come from the slice and the IQR
    from two lookups on that sorted copy (no ``np.percentile`` overhead).
    """
    count = min(window, int(values.size))
    if count <= 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    sample = values[-count:]
    mean = float(np.mean(sample))
    std = float(np.std(sample))
    iqr = 0.0
    if count > 1:
        ordered = np.sort(sample)
        iqr = _quantile_sorted(ordered, 0.75) - _quantile_sorted(ordered, 0.25)
    return (mean, std, iqr, float(np.min(sample)), float(np.max(sample)))


def _median_or(values, default=0.0):
    if values.size == 0:
        return default
    return float(np.median(values))


def _trend_slope(values):
    count = int(values.size)
    if count < 2:
        return 0.0
    y = np.asarray(values, dtype=np.float64)
    x = np.arange(count, dtype=np.float64)
    centered = x - x.mean()
    denominator = float(np.sum(centered * centered))
    if denominator <= 0.0:
        return 0.0
    return float(np.sum(centered * (y - y.mean())) / denominator)


def _volatility_ratio(values):
    short_count = min(VOLATILITY_SHORT_WINDOW, int(values.size))
    long_count = min(VOLATILITY_LONG_WINDOW, int(values.size))
    if short_count < 2 or long_count < 2:
        return 0.0
    short_std = float(np.std(values[-short_count:]))
    long_std = float(np.std(values[-long_count:]))
    if long_std < EPS:
        return 0.0 if short_std < EPS else VOLATILITY_LIMIT
    return float(min(short_std / long_std, VOLATILITY_LIMIT))


def _blank_history_values():
    values = [0.0] * len(SHARED_FEATURES)
    values[SHARED_FEATURES.index("days_since_prev_post")] = -1.0
    values[SHARED_FEATURES.index("median_inter_post_gap_days")] = -1.0
    return values


def _history_features(index_entry, t_dt, max_history_posts):
    """Shared history features, the usual result and per-format context.

    Returns ``(values, usual_result, context, allowed_log_views)``.
    """
    t_sec = t_dt.timestamp()
    cutoff_sec = (t_dt - timedelta(days=LAG_DAYS)).timestamp()
    if index_entry is None:
        return _blank_history_values(), None, _empty_context(), np.asarray([], dtype=np.float64)

    secs = index_entry["secs"]
    views = index_entry["views"]
    log_views = index_entry["log_views"]
    formats = index_entry["formats"]
    log_durs = index_entry["log_durs"]

    # Appendix rule: full allowed history, independent of any cap.
    full_allowed_end = int(bisect.bisect_right(secs.tolist(), cutoff_sec))
    if full_allowed_end >= USUAL_WINDOW:
        usual_result = float(np.median(views[full_allowed_end - USUAL_WINDOW : full_allowed_end]))
    else:
        usual_result = None

    # Prior window strictly before t; capped for the 3-post cold-start regime.
    prior_end = int(bisect.bisect_left(secs.tolist(), t_sec))
    prior_start = 0 if max_history_posts is None else max(0, prior_end - max_history_posts)
    prior_secs = secs[prior_start:prior_end]
    prior_formats = formats[prior_start:prior_end]

    # Allowed (lag-filtered) view history inside the prior window.
    allowed_end = prior_start + int(bisect.bisect_right(prior_secs.tolist(), cutoff_sec))
    allowed_views = views[prior_start:allowed_end]
    allowed_log_views = log_views[prior_start:allowed_end]
    allowed_secs = secs[prior_start:allowed_end]
    allowed_formats = formats[prior_start:allowed_end]
    allowed_log_durs = log_durs[prior_start:allowed_end]
    n_allowed = int(allowed_end - prior_start)

    if usual_result is not None:
        features_usual = usual_result
    elif n_allowed > 0:
        features_usual = float(np.median(allowed_views))
    else:
        features_usual = 0.0
    log_usual = float(np.log(features_usual + 1.0))
    lifts = allowed_log_views - log_usual

    values = []
    for window in ROLLING_WINDOWS:
        values.extend(_rolling_stats(lifts, window))

    if n_allowed > 0:
        recent_3 = _median_or(allowed_log_views[-RECENT_MOMENTUM_WINDOW :])
        recent_10 = _median_or(allowed_log_views[-RECENT_LONG_WINDOW :])
        momentum = recent_3 - recent_10
        recent_views = allowed_views[-min(USUAL_WINDOW, n_allowed) :]
        frac_above = float(np.mean(recent_views > features_usual))
        trend_values = allowed_log_views[-min(TREND_WINDOW, n_allowed) :]
    else:
        momentum = 0.0
        frac_above = 0.0
        trend_values = np.asarray([], dtype=np.float64)
    values.extend(
        [
            momentum,
            _trend_slope(trend_values),
            frac_above,
            _volatility_ratio(allowed_log_views),
        ]
    )

    # Posting cadence & recency (timestamps only, strictly before t).
    n_prior = int(prior_secs.size)
    days_since_prev = float((t_sec - prior_secs[-1]) / 86400.0) if n_prior > 0 else -1.0
    posts_last_7d = float(np.sum(prior_secs > t_sec - 7 * 86400.0))
    posts_last_28d = float(np.sum(prior_secs > t_sec - 28 * 86400.0))
    posts_last_90d = float(np.sum(prior_secs > t_sec - 90 * 86400.0))
    median_gap = float(np.median(np.diff(prior_secs)) / 86400.0) if n_prior >= 2 else -1.0
    span_days = float((allowed_secs[-1] - allowed_secs[0]) / 86400.0) if n_allowed >= 2 else 0.0
    values.extend([days_since_prev, posts_last_7d, posts_last_28d, posts_last_90d, median_gap, float(n_allowed), span_days])

    # Format baseline from allowed history.
    valid_mask = allowed_formats >= 0
    valid_count = int(np.sum(valid_mask))
    short_mask = (allowed_formats == 1) & valid_mask
    long_mask = (allowed_formats == 0) & valid_mask
    short_count = int(np.sum(short_mask))
    long_count = int(np.sum(long_mask))
    if valid_count > 0:
        shorts_share = short_count / valid_count
        short_lift = _median_or(lifts[short_mask]) if short_count > 0 else 0.0
        long_lift = _median_or(lifts[long_mask]) if long_count > 0 else 0.0
        gap = short_lift - long_lift if (short_count > 0 and long_count > 0) else 0.0
        median_log_duration = float(np.median(allowed_log_durs[valid_mask]))
        dominant = 1 if short_count * 2 >= valid_count else 0
        has_dominant = True
    else:
        shorts_share = 0.0
        short_lift = 0.0
        long_lift = 0.0
        gap = 0.0
        median_log_duration = 0.0
        dominant = 0
        has_dominant = False
    values.extend([shorts_share, median_log_duration, short_lift, long_lift, gap])

    context = {
        "n_allowed": n_allowed,
        "short_count": short_count,
        "long_count": long_count,
        "dominant": dominant,
        "has_dominant": has_dominant,
        "short_lift": short_lift,
        "long_lift": long_lift,
        "prior_secs": prior_secs,
        "prior_formats": prior_formats,
        "allowed_log_views": allowed_log_views,
    }
    return values, usual_result, context, allowed_log_views


def _empty_context():
    return {
        "n_allowed": 0,
        "short_count": 0,
        "long_count": 0,
        "dominant": 0,
        "has_dominant": False,
        "short_lift": 0.0,
        "long_lift": 0.0,
        "prior_secs": np.asarray([], dtype=np.float64),
        "prior_formats": np.asarray([], dtype=np.int8),
        "allowed_log_views": np.asarray([], dtype=np.float64),
    }


def _post_only_features(row, t_dt, context):
    """Post-specific features for ``mode='post'`` (all zero in plan mode)."""
    title = str(row.get("title") or "")
    description = str(row.get("description") or "")
    duration_sec = _duration_seconds(row.get("duration"))
    has_duration = duration_sec is not None
    is_short = bool(has_duration and duration_sec <= SHORTS_MAX_SECONDS)

    if has_duration:
        log_duration = float(np.log1p(duration_sec))
        is_short_value = 1.0 if is_short else 0.0
        matches = 1.0 if (context["has_dominant"] and int(is_short) == context["dominant"]) else 0.0
        if is_short and context["short_count"] > 0:
            prior_lift = context["short_lift"]
        elif (not is_short) and context["long_count"] > 0:
            prior_lift = context["long_lift"]
        else:
            prior_lift = 0.0
    else:
        duration_sec = 0.0
        log_duration = 0.0
        is_short_value = 0.0
        matches = 0.0
        prior_lift = 0.0

    dow_angle = 2.0 * math.pi * t_dt.weekday() / 7.0
    hour_angle = 2.0 * math.pi * (t_dt.hour + t_dt.minute / 60.0) / 24.0
    if has_duration and context["prior_secs"].size > 0:
        matching = np.where(context["prior_formats"] == (1 if is_short else 0))[0]
        if matching.size > 0:
            latest_sec = float(context["prior_secs"][matching[-1]])
            days_since_same_format = (t_dt.timestamp() - latest_sec) / 86400.0
        else:
            days_since_same_format = -1.0
    else:
        days_since_same_format = -1.0

    letters = [ch for ch in title if ch.isalpha()]
    uppercase_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters) if letters else 0.0
    hashtags = {match.lower() for match in HASHTAG_RE.findall(title)}
    hashtags |= {match.lower() for match in HASHTAG_RE.findall(description)}
    tags = {tag.lower() for tag in normalize_tags(row.get("tags"))}
    tag_count = float(len(tags | hashtags))

    return [
        float(duration_sec),
        log_duration,
        is_short_value,
        matches,
        float(prior_lift),
        math.sin(dow_angle),
        math.cos(dow_angle),
        math.sin(hour_angle),
        math.cos(hour_angle),
        float(days_since_same_format),
        float(len(title)),
        float(len(title.split())),
        float(uppercase_ratio),
        float(sum(1 for ch in title if ch.isdigit())),
        1.0 if "?" in title else 0.0,
        1.0 if "!" in title else 0.0,
        tag_count,
        float(sum(1 for ch in title if ord(ch) > 127)),
        float(len(description)),
    ]


def extract_base_features(
    rows,
    history_by_creator=None,
    mode="post",
    max_history_posts=None,
):
    """Extract the 70 non-text features for each target row.

    Returns a dict with ``X`` (70 columns), ``feature_names``, ``meta``
    (per-row usual result, target and regime metadata), ``mode`` and
    ``max_history_posts``.
    """
    mode = _validate_mode(mode)
    max_history_posts = _validate_max_history(max_history_posts)
    rows = list(rows)
    history_index = _build_history_index(history_by_creator, rows)
    return _extract_with_index(rows, history_index, mode, max_history_posts)


def _batched_history_features(rows, history_index, mode, max_history_posts):
    """Compute history features for many rows, grouped by creator."""
    order = sorted(
        range(len(rows)),
        key=lambda i: (str(rows[i]["channel_id"]), _coerce_dt(rows[i]["published_at"])),
    )
    grouped = {}
    for position in order:
        cid = str(rows[position]["channel_id"]).strip()
        grouped.setdefault(cid, []).append(position)

    vectors = np.zeros((len(rows), len(BASE_FEATURE_NAMES)), dtype=np.float64)
    meta = [None] * len(rows)
    for cid, positions in grouped.items():
        entry = history_index.get(cid)
        for position in positions:
            row = rows[position]
            t_dt = _coerce_dt(row["published_at"])
            views = _non_negative_float(row["view_count"], "view_count")
            shared_values, usual_result, context, allowed_log_views = _history_features(
                entry, t_dt, max_history_posts
            )
            if mode == "post":
                post_values = _post_only_features(row, t_dt, context)
            else:
                post_values = [0.0] * len(POST_ONLY_BASE_FEATURES)
            vectors[position] = np.asarray(shared_values + post_values, dtype=np.float64)
            target = (
                float(np.log((views + 1.0) / (usual_result + 1.0)))
                if usual_result is not None
                else None
            )
            meta[position] = {
                "video_id": str(row.get("video_id") or ""),
                "channel_id": cid,
                "published_at": _format_utc(t_dt),
                "view_count": views,
                "usual_result": usual_result,
                "target": target,
                "n_allowed": int(context["n_allowed"]),
                "volatility_ratio": _volatility_ratio(allowed_log_views),
            }
    return vectors, meta


def _extract_with_index(rows, history_index, mode, max_history_posts):
    vectors, meta = _batched_history_features(rows, history_index, mode, max_history_posts)
    return {
        "X": vectors,
        "feature_names": list(BASE_FEATURE_NAMES),
        "meta": meta,
        "mode": mode,
        "max_history_posts": max_history_posts,
    }


def _legacy_extract_with_index(rows, history_index, mode, max_history_posts):
    vectors = []
    meta = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Each target row must be a mapping")
        if "channel_id" not in row or "published_at" not in row:
            raise ValueError("Target row must contain 'channel_id' and 'published_at'")
        cid = str(row["channel_id"]).strip()
        if not cid:
            raise ValueError("Target row has an empty channel_id")
        t_dt = _coerce_dt(row["published_at"])
        if "view_count" not in row:
            raise ValueError("Target row is missing 'view_count'")
        views = _non_negative_float(row["view_count"], "view_count")

        shared_values, usual_result, context, allowed_log_views = _history_features(
            history_index.get(cid), t_dt, max_history_posts
        )
        if mode == "post":
            post_values = _post_only_features(row, t_dt, context)
        else:
            post_values = [0.0] * len(POST_ONLY_BASE_FEATURES)
        vectors.append(shared_values + post_values)
        target = (
            float(np.log((views + 1.0) / (usual_result + 1.0)))
            if usual_result is not None
            else None
        )
        meta.append(
            {
                "video_id": str(row.get("video_id") or ""),
                "channel_id": cid,
                "published_at": _format_utc(t_dt),
                "view_count": views,
                "usual_result": usual_result,
                "target": target,
                "n_allowed": int(context["n_allowed"]),
                "volatility_ratio": _volatility_ratio(allowed_log_views),
            }
        )

    matrix = (
        np.asarray(vectors, dtype=np.float64)
        if vectors
        else np.zeros((0, len(BASE_FEATURE_NAMES)), dtype=np.float64)
    )
    return {
        "X": matrix,
        "feature_names": list(BASE_FEATURE_NAMES),
        "meta": meta,
        "mode": mode,
        "max_history_posts": max_history_posts,
    }


def assemble_features(base_bundle, text_svd=None, mode=None):
    """Append the 16 SVD columns and enforce plan-mode zeroing."""
    if not isinstance(base_bundle, Mapping) or "X" not in base_bundle:
        raise ValueError("base_bundle must be a bundle returned by extract_base_features")
    bundle_mode = _validate_mode(mode if mode is not None else base_bundle.get("mode", "post"))
    base_x = np.asarray(base_bundle["X"], dtype=np.float64)
    if base_x.ndim != 2 or base_x.shape[1] != len(BASE_FEATURE_NAMES):
        raise ValueError(f"base_bundle X must have {len(BASE_FEATURE_NAMES)} columns, got {base_x.shape}")
    n_rows = base_x.shape[0]
    post_indexes = [_POST_ONLY_BASE_INDEX[name] for name in POST_ONLY_BASE_FEATURES]
    base_x = base_x.copy()
    if bundle_mode == "plan":
        base_x[:, post_indexes] = 0.0
        text_matrix = np.zeros((n_rows, TEXT_SVD_DIM), dtype=np.float64)
    else:
        if text_svd is None:
            text_matrix = np.zeros((n_rows, TEXT_SVD_DIM), dtype=np.float64)
        else:
            text_matrix = np.asarray(text_svd, dtype=np.float64)
            if text_matrix.shape != (n_rows, TEXT_SVD_DIM):
                raise ValueError(f"text_svd must have shape {(n_rows, TEXT_SVD_DIM)}, got {text_matrix.shape}")
    return {
        "X": np.hstack([base_x, text_matrix]),
        "feature_names": list(FEATURE_NAMES),
        "meta": base_bundle.get("meta", []),
        "mode": bundle_mode,
        "max_history_posts": base_bundle.get("max_history_posts"),
    }


def extract_features(rows, history_by_creator=None, mode="post", max_history_posts=None, text_vectorizer=None):
    """Extract the full feature matrix plus per-row metadata.

    ``text_vectorizer`` must be fitted on strictly training posts. In
    ``plan`` mode it is ignored and all post-specific columns are zeroed.
    """
    mode = _validate_mode(mode)
    base_bundle = extract_base_features(
        rows,
        history_by_creator=history_by_creator,
        mode=mode,
        max_history_posts=max_history_posts,
    )
    text_svd = None
    if mode == "post" and text_vectorizer is not None:
        text_svd = text_vectorizer.transform(build_texts(rows))
    assembled = assemble_features(base_bundle, text_svd=text_svd, mode=mode)
    return {
        "X": assembled["X"],
        "feature_names": list(FEATURE_NAMES),
        "meta": base_bundle["meta"],
        "mode": mode,
        "max_history_posts": base_bundle["max_history_posts"],
    }
