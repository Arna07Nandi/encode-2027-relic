# Technical Report

Spend It Right (EnCode 2027): four decision-focused ML agents coupled into one exact HiGHS MILP, with locked single-shot `final_test` results. Frozen commit `5c2b989`, remote tree-equivalent `1e0817b`.

## 1. System Architecture and Decision-Focused Coupling

- **Agent 1 (Influencer Intel)** predicts `log1p(views)` and conformal intervals `[q10, q90]` with Adaptive Split CQR. Its downside `q10` gives the planner `v_low` (and median prediction gives `v_med`).
- **Agent 2 (Trend Scout)** produces a ranked rising-topic list. Rising-topic brief alignment scales each creator with `relevance` in `[0.5, 1.5]`.
- **Agent 3 (Campaign Auditor)** scores manipulation risk. The solver uses a hinged Noisy-OR fraud weight `w_audit = max(0, 1 - auditor_weight * excess^0.7)` above `tau`, with `clean_risk_p90` calibrated strictly on `train` clean draws (clamped to `[0.40, 0.70]`). Flagged or over-threshold creators can be excluded when at least 4 safe affordable creators remain.
- **Agent 4 (Spending Plan MILP)** maximizes `v_risk * P(Poisson(lambda) >= k) * w_audit * relevance` per creator for `k = 1..3` post slots. `v_risk = (1 - risk_aversion) * v_med + risk_aversion * v_low`. Post delivery probability is monotone in `k`, with `lambda` from strictly prior 28/56/84-day cadence. Constraints: spend `<= budget`, `>= 4` creators, `<= 2` creators with `>= 1,000,000` followers, `<= 3` posts per creator, `<= 35%` of budget per creator. Solved exactly with HiGHS.
- **Grounded FastAPI orchestrator** builds deterministic numbers from models and the planner. `verify_grounded_numbers` then rejects any narrative number not present in the allowed set, so no UI or memo number is hallucinated.

## 2. Zero-Leakage and Code-Freeze Protocol

- **Temporal splits (seed 42):** `train < 2026-08-03T10:16:55Z`; `tuning` to `2026-09-28T10:16:55Z`; `final_test` `2026-09-28T10:16:55Z` to `2026-11-23T10:16:55Z`.
- **7-day target maturity lag:** view-target features use history at or before `published_at - 7 days`.
- **Mode isolation:** `post_mode` uses all allowed prior history; `plan_mode` uses only posts strictly before the plan date. No future captions or upload schedules.
- **`subscriber_count` ban:** subscriber counts are used only for the rate card and Most-Followed baseline, never as ML features.
- **43-unseen-creator holdout:** `0` unseen creators in training; `0` unseen posts loaded in training; `0` `final_test` posts loaded in training.
- **Freeze verification:** `tests/test_final_test_lock.py` checks the 8 frozen model SHA-256 hashes in `docs/CODE_FREEZE.md`, report existence/compactness, integrity zeros, and dynamic-budget invariants.
- **Single-shot guarantee:** `refit_on_final_test: false`, `single_shot_no_tune: true`.

## 3. Tuning vs. Locked `final_test` Comparison

### Agent 1 (Influencer Intel)

| Slice | Tuning MAE | `final_test` MAE | Baseline MAE | Coverage | Width red. |
| --- | --- | --- | --- | --- | --- |
| `seen_post` / `post_full_history_dropout` | 0.9417 | 0.9120 | 0.9919 | 0.7901 | 7.15% |
| `seen_plan` | — | 0.9609 | 0.9919 | 0.7912 | 1.81% |
| `unseen_43_full` / `unseen_5fold_full` | 0.9554 | 0.8493 | 0.9448 | 0.7922 | 10.33% |
| `unseen_43_3post` / `unseen_5fold_3post` | 1.0002 | 0.9267 | 0.9448 | 0.7884 | 2.83% |

All 4 slices are `clear_win` (creator-bootstrap CI above zero; `3post` CI low `+0.0003`).

### Agent 2 (Trend Scout)

| Method | Tuning hits/10 | Tuning Spearman | `final_test` hits/10 | `final_test` Spearman |
| --- | --- | --- | --- | --- |
| Model | 3.6 | 0.2569 | 3.5 | 0.3960 |
| Last-month baseline | 1.0 | -0.2240 | 1.0 | -0.4984 |
| Random | 2.0 | — | 2.0 | — |

### Agent 3 (Campaign Auditor)

| Method | Tuning hits/10 | Tuning F1 | `final_test` hits/10 | `final_test` F1 | `final_test` accuracy |
| --- | --- | --- | --- | --- | --- |
| `model_full` | 7.05 | 0.705 | 7.10 | 0.710 | 0.8840 |
| `model_views_only` | 6.80 | 0.680 | 6.60 | 0.660 | 0.8640 |
| Jump baseline | 2.35 | 0.235 | 2.25 | 0.225 | 0.6900 |

Unseen `final_test` (41/43 creators sampled, 17 altered, 96 instances): accuracy `90.62%`, recall `66.67%`.

### Agent 4 (Spending Plan MILP, mean views)

| Scenario | Tuning `milp_full` | `final_test` `milp_full` | `final_test` baseline |
| --- | --- | --- | --- |
| Clean All | 17,651,568 | 7,260,747 (`+808.37%`, 5/5 wins) | 799,318 |
| Clean Gaming | 17,747,098 | 7,657,495 (`+675.39%`, 5/5 wins) | 987,565 |
| Stress 20% Altered (`auditor_on` vs `off`) | 12,273,359 vs 11,160,939 | 6,054,568 (`+804.96%`) vs 4,300,008 (`+542.71%`) | 669,045 |

Stress waste: `auditor_on` `₹41,000` (`2` altered) vs `auditor_off` `₹13,71,000` (`13` altered).

### Key Ablations

1. **Agent 3 `model_full` vs `model_views_only`:** VPL/engagement features lift `spike` recall from `8.33%` to `31.67%` (`3.8x`), and overall `F1` from `0.660` to `0.710`. Deletion recall trades from `83.33%` to `76.67%`.
2. **Agent 4 Stress `milp_auditor_on` vs `milp_auditor_off`:** wasted fraud spend drops from `₹13,71,000` to `₹41,000` (`-97.0%`, `₹13,30,000` saved), while realized views rise `+40.8%` (`4.30M` to `6.05M`).
3. **Agent 4 Clean `milp_full` vs `milp_risk_neutral`:** `milp_full` wins on `clean_all` (`7,260,747` vs `7,208,791`) and trades `-1.96%` upside on `clean_gaming` (`7,657,495` vs `7,810,698`) for downside and fraud resilience.

Slice diagnostics, failures, and the v2 calibration roadmap are in [CALIBRATION_AND_ROADMAP.md](CALIBRATION_AND_ROADMAP.md).
