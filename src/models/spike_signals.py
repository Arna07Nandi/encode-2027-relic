"""Spike and engagement-decoupling signals for Campaign Auditor."""

from src.models.auditor_common import *

def _group_spike(chrono, views_only):
    n = len(chrono)
    dts = [item[0] for item in chrono]
    views = [_views(item[2]) for item in chrono]
    log_views = [math.log1p(v) for v in views]
    ranges = _window_ranges(dts)
    valid = [k for k in range(n) if _likes(chrono[k][2]) >= 5.0]
    total_valid = len(valid)
    vpl = [None] * n
    for k in valid:
        vpl[k] = math.log1p(views[k]) - math.log1p(_likes(chrono[k][2]))

    local_min = local_med = boxcar = 0.0
    lmin_vpl = lmed_vpl = gmin_vpl = 0.0
    for i, j in ranges:
        before = list(range(max(0, i - CONTEXT_POSTS), i))
        after = list(range(j, min(n, j + CONTEXT_POSTS)))
        ctx = before + after
        if len(ctx) < MIN_CONTEXT_POSTS:
            ctx = [k for k in range(n) if k < i or k >= j]

        ctx_logs = [log_views[k] for k in ctx]
        ctx_med = _median(ctx_logs)
        diffs = [log_views[k] - ctx_med for k in range(i, j)]
        wmin = min(diffs)
        wmed = _median(diffs)
        local_min = max(local_min, wmin)
        local_med = max(local_med, wmed)

        med_w = _median([log_views[k] for k in range(i, j)])
        med_before = _median([log_views[k] for k in before]) if len(before) >= 2 else None
        med_after = _median([log_views[k] for k in after]) if len(after) >= 2 else None
        if med_before is not None and med_after is not None:
            cand = min(med_w - med_before, med_w - med_after)
        elif med_before is not None:
            cand = med_w - med_before
        elif med_after is not None:
            cand = med_w - med_after
        else:
            cand = 0.0
        boxcar = max(boxcar, cand)

        if not views_only and total_valid >= MIN_VALID_LIKES_CREATOR:
            inside_valid = [k for k in range(i, j) if vpl[k] is not None]
            if len(inside_valid) >= MIN_VALID_LIKES_WINDOW:
                ctx_valid = [k for k in ctx if vpl[k] is not None]
                if len(ctx_valid) >= MIN_VALID_LIKES_CONTEXT:
                    ctx_med_vpl = _median([vpl[k] for k in ctx_valid])
                    vd = [vpl[k] - ctx_med_vpl for k in inside_valid]
                    lmin_vpl = max(lmin_vpl, min(vd))
                    lmed_vpl = max(lmed_vpl, _median(vd))
                leave_valid = [k for k in range(n) if (k < i or k >= j) and vpl[k] is not None]
                if len(leave_valid) >= 2:
                    leave_med = _median([vpl[k] for k in leave_valid])
                    mad = _median([abs(vpl[k] - leave_med) for k in leave_valid])
                    scale = max(mad, VPL_MAD_FLOOR)
                    gd = [(vpl[k] - leave_med) / scale for k in inside_valid]
                    gmin_vpl = max(gmin_vpl, min(gd))

    usuals = _usuals(dts, views)
    best_jump = 0.0
    for i, j in ranges:
        for k in range(i + 1, j):
            if usuals[k - 1] is None or usuals[k] is None:
                continue
            best_jump = max(best_jump, min(
                views[k - 1] / (usuals[k - 1] + 1.0),
                views[k] / (usuals[k] + 1.0),
            ))
    return {
        "local_window_min_view_lift": float(local_min),
        "local_window_med_view_lift": float(local_med),
        "local_step_boxcar": float(boxcar),
        "window_consec_jump": float(math.log1p(best_jump)),
        "local_min_vpl_lift": float(lmin_vpl),
        "local_med_vpl_lift": float(lmed_vpl),
        "global_min_vpl_lift": float(gmin_vpl),
        "n_windows": len(ranges),
    }


def spike_score(posts, views_only=False):

    chrono = _chrono(posts)
    out = {
        "spike_score": 0.0,
        "local_window_min_view_lift": 0.0,
        "local_window_med_view_lift": 0.0,
        "local_step_boxcar": 0.0,
        "window_consec_jump": 0.0,
        "local_min_vpl_lift": 0.0,
        "local_med_vpl_lift": 0.0,
        "global_min_vpl_lift": 0.0,
        "window_min_view_lift": 0.0,
        "window_median_view_lift": 0.0,
        "window_min_vpl_excess": 0.0,
        "window_median_vpl_excess": 0.0,
        "engagement_mismatch_score": 0.0,
        "views_only": bool(views_only),
        "n_posts": len(chrono),
        "n_windows": 0,
    }
    if len(chrono) < 2:
        return out
    groups = _format_groups(chrono)
    keys = SPIKE_FEATURES
    best = {key: 0.0 for key in keys}
    n_windows = 0
    for group in groups:
        if len(group) < 2:
            continue
        result = _group_spike(group, views_only)
        n_windows += result["n_windows"]
        for key in keys:
            best[key] = max(best[key], result[key])
    out.update(best)
    out.update({
        "window_min_view_lift": float(best["local_window_min_view_lift"]),
        "window_median_view_lift": float(best["local_window_med_view_lift"]),
        "window_min_vpl_excess": float(best["local_min_vpl_lift"]),
        "window_median_vpl_excess": float(best["local_med_vpl_lift"]),
        "spike_score": float(
            best["local_window_min_view_lift"] + best["local_window_med_view_lift"]
            + 0.5 * best["window_consec_jump"]
        ),
        "engagement_mismatch_score": float(
            0.0 if views_only else max(
                best["local_min_vpl_lift"], best["local_med_vpl_lift"],
                best["global_min_vpl_lift"],
            )
        ),
        "n_windows": n_windows,
    })
    return out


