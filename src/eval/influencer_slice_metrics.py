"""Slice diagnostics for Influencer Intel tuning evaluation."""

import numpy as np

BANDS = ["<10k", "10k-49,999", "50k-249,999", "250k-999,999", "1M+"]


def subscriber_band(count):
    try:
        value = int(count)
    except (TypeError, ValueError):
        return "unknown"
    if value < 10000:
        return "<10k"
    if value < 50000:
        return "10k-49,999"
    if value < 250000:
        return "50k-249,999"
    if value < 1000000:
        return "250k-999,999"
    return "1M+"


def _row_value(row, key, creator_info):
    if isinstance(row, dict):
        if key in row and row.get(key) is not None:
            return row.get(key)
        cid = row.get("channel_id") or row.get("creator_id")
        if cid is not None and creator_info and str(cid) in creator_info:
            info = creator_info[str(cid)]
            if isinstance(info, dict) and key in info:
                return info.get(key)
            if key == "subscriber_band" and "subscriber_count" in info:
                return subscriber_band(info.get("subscriber_count"))
            if key == "domain" and "domain" in info:
                return info.get("domain")
    return None


def _metrics(y_true, y_pred, y_low, y_high):
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    low = np.asarray(y_low, dtype=float)
    high = np.asarray(y_high, dtype=float)
    mae = float(np.mean(np.abs(true - pred))) if true.size else 0.0
    coverage = float(np.mean((true >= low) & (true <= high))) if true.size else 0.0
    return {
        "mae": mae,
        "coverage": coverage,
        "coverage_in_band": bool(0.75 <= coverage <= 0.85),
        "n": int(true.size),
    }


def compute_slice_metrics(
    rows,
    y_true,
    y_pred,
    y_low,
    y_high,
    *,
    creator_info=None,
    domain_of=None,
    subscriber_band_of=None,
):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    y_low = np.asarray(y_low, dtype=float).ravel()
    y_high = np.asarray(y_high, dtype=float).ravel()
    rows = list(rows) if rows is not None else [{}] * y_true.size
    if len(rows) != y_true.size:
        rows = rows + [{}] * (y_true.size - len(rows))

    by_domain = {}
    by_band = {band: {"indices": []} for band in BANDS}
    for i, row in enumerate(rows):
        if domain_of is not None:
            domain = domain_of(row, i)
        else:
            domain = _row_value(row, "domain", creator_info)
        if subscriber_band_of is not None:
            band = subscriber_band_of(row, i)
        else:
            band = _row_value(row, "subscriber_band", creator_info)
            if band is None:
                count = _row_value(row, "subscriber_count", creator_info)
                if count is not None:
                    band = subscriber_band(count)
        domain = "unknown" if domain is None else str(domain)
        band = "unknown" if band is None else str(band)
        by_domain.setdefault(domain, []).append(i)
        by_band.setdefault(band, {"indices": []})
        by_band[band].setdefault("indices", []).append(i)

    domain_result = {}
    for domain, indices in by_domain.items():
        idx = np.asarray(indices, dtype=int)
        domain_result[domain] = _metrics(
            y_true[idx], y_pred[idx], y_low[idx], y_high[idx]
        )

    band_result = {}
    for band, payload in by_band.items():
        indices = payload.get("indices", [])
        if not indices:
            continue
        idx = np.asarray(indices, dtype=int)
        band_result[band] = _metrics(
            y_true[idx], y_pred[idx], y_low[idx], y_high[idx]
        )

    result = {
        "domain": domain_result,
        "subscriber_band": band_result,
        "by_domain": domain_result,
        "by_subscriber_band": band_result,
    }
    return result


slice_metrics = compute_slice_metrics
influencer_slice_metrics = compute_slice_metrics
