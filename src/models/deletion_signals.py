"""Gap and deletion signals for Campaign Auditor."""

from src.models.auditor_common import *


def deletion_score(posts):
    chrono = _chrono(posts)
    n = len(chrono)
    out = {
        "deletion_score": 0.0, "max_gap_fraction": 0.0, "max_gap_vs_p90": 0.0,
        "max_gap_vs_median": 0.0, "top1_to_top2_gap_ratio": 0.0,
        "local_missing_posts": 0.0, "gap_span_x_missing": 0.0,
        "interior_max_gap_fraction": 0.0, "n_posts": n,
    }
    if n < 2:
        return out
    dts = [item[0] for item in chrono]
    gaps = [(dts[i + 1] - dts[i]).total_seconds() / DAY_SECONDS for i in range(n - 1)]
    span = max((dts[-1] - dts[0]).total_seconds() / DAY_SECONDS, 1.0)
    max_gap = max(gaps)
    p90 = float(np.percentile(np.asarray(gaps, dtype=float), 90))
    vs_med = max_gap / max(_median(gaps), 1.0)
    vs_p90 = max_gap / max(p90, 1.0)
    ordered = sorted(gaps)
    top_ratio = ordered[-1] / max(ordered[-2] if len(ordered) >= 2 else 0.0, 1.0)
    local_missing = gap_span = 0.0
    for i, gap in enumerate(gaps):
        neighbors = gaps[max(0, i - 5):i] + gaps[i + 1:min(len(gaps), i + 6)]
        local_med = _median(neighbors) if neighbors else 0.0
        missing = math.log1p(gap / max(local_med, 0.5))
        local_missing = max(local_missing, missing)
        gap_span = max(gap_span, (gap / span) * missing)
    interior = gaps[2:-2]
    interior_frac = max(interior) / span if interior else 0.0
    out.update({
        "deletion_score": float(
            math.log1p(top_ratio) + 0.5 * math.log1p(vs_med)
            + 0.3 * math.log1p(vs_p90) + local_missing + gap_span
            + 2.0 * interior_frac
        ),
        "max_gap_fraction": float(max_gap / span),
        "max_gap_vs_p90": float(vs_p90), "max_gap_vs_median": float(vs_med),
        "top1_to_top2_gap_ratio": float(top_ratio),
        "local_missing_posts": float(local_missing),
        "gap_span_x_missing": float(gap_span),
        "interior_max_gap_fraction": float(interior_frac),
    })
    return out
