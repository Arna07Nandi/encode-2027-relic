# Calibration Audit and Roadmap

Locked single-shot `final_test` diagnostics (frozen commit `5c2b989`, remote tree-equivalent `1e0817b`) and the leak-free v2 calibration plan.

## 1. Honest Calibration Slice Audit (Agent 1 Influencer Intel)

Coverage target band is `[75%, 85%]`.

| Subscriber band | Tuning `post_full_history_dropout` (`n=9544`) | `seen_final_test_post` (`n=11,746`) | `unseen_43_final_test_full` (`n=1,054`) |
| --- | --- | --- | --- |
| `<10k` | 77.99% (`n=1413`) | 77.54% (`n=2182`) | 83.97% (`n=156`) |
| `10k-49,999` | 70.00% (`n=2153`) | 77.47% (`n=2738`) | **74.86%** (`n=179`) |
| `50k-249,999` | 80.55% (`n=1661`) | 81.37% (`n=2029`) | **69.35%** (`n=124`) |
| `250k-999,999` | 80.73% (`n=2076`) | 80.36% (`n=2296`) | 82.25% (`n=276`) |
| `1M+` | 78.31% (`n=2241`) | 78.81% (`n=2501`) | 80.56% (`n=319`) |

- `seen_final_test_post`: **5/5** tiers in band, overall coverage `79.01%` (all tiers in `[77.47%, 81.37%]`).
- `unseen_43_final_test_full`: overall coverage `79.22%`, but **2/5** tiers miss the band:
  - `10k-49,999`: `74.86%` (`n=179`, MAE `1.0408`, width `3.2296`). One post shy of `75%` (`134/179`; `135/179 = 75.42%`). This echoes the mid-tier volatility seen on tuning (`70.00%`).
  - `50k-249,999`: `69.35%` (`n=124`, MAE `0.9744`, width `2.9481`). Small-sample creator clustering: one or two format-shifting unseen channels move band coverage by roughly 6–10 percentage points.

Structural root causes:
1. `subscriber_count` is banned as a model feature by contest rules, so the model cannot directly separate subscriber tiers.
2. Mid-growth channels (`10k–250k`) show the sharpest format and cadence regime shifts.
3. Unweighted post-level Split CQR lets high-frequency uploaders dominate `cqr_cal`, so calibration targets frequent posters rather than a newly drawn creator.

## 2. Other Honest Holdout Caveats

- **`unseen_43_final_test_3post` is a razor-thin win:** MAE `0.9267` vs `0.9448`, `ci_low = +0.0003`, coverage `78.84%`.
- **Agent 3 `spike` recall is low (`31.67%`, `19/60`):** compared with `deletion` (`76.67%`) and `topic_swap` (`96.25%`). This leaves `2` altered creators (`₹41,000` wasted) in the stress test. The jump baseline also reaches `26.67%` spike recall, so spike detection is barely above that baseline.
- **Agent 4 `clean_gaming` risk-aversion cost:** `7.66M` vs `7.81M` risk-neutral (`-1.96%`). The risk premium buys resilience on clean/gaming mixes and downside protection, but it is a real cost.
- **No `final_test` retune:** every number above was produced once from frozen artifacts. Nothing was changed after the first `final_test` metric.

## 3. Leak-Free v2 Calibration Roadmap

v1 stays frozen at `e0f5e63`. No retuning was done after opening `final_test`. The v2 improvements below must be developed, selected, and validated strictly on `train`/`tuning` with 5-fold creator-disjoint CV (or later data collected after November 2026), never on the locked `final_test` or the 43 unseen creators.

1. **Creator-Inverse-Weighted Split CQR:** weight each calibration post by `1 / n_i` (where `n_i` is that creator's calibration count), so conformity quantiles target coverage for a newly drawn unseen creator instead of prolific uploaders.
2. **Rule-Compliant Hierarchical Mondrian CQR:** stratify calibration only by causal prior-view reach proxies (for example `median_log_views_prior` tertiles or quartiles) and rolling IQR/MAD dispersion. Never use `subscriber_count`. Apply empirical-Bayes shrinkage toward the global quantile for strata with fewer than 30 calibration creators.
3. **Locally Normalized (Multiplicative) Conformity Scores:** normalize residuals by predicted spread `max(q90 - q10, eps)`, so volatile mid-growth channels get wider safety margins without inflating intervals for steady `1M+` creators.
4. **Worst-Band CV Gate:** select v2 calibration parameters strictly by lifting the worst subscriber-band 5-fold CV coverage to `>= 75%` on `train` + `tuning`, while keeping mean interval width below the usual-result baseline.

Success criteria for v2 are: 5/5 bands `>= 75%` on creator-disjoint CV, no width regression, and `3post` cold-start CI low above zero. These criteria are not yet met in v1; the two unseen-band dips and thin `3post` margin are the honest open gaps.
