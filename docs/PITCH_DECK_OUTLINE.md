# Pitch Deck Outline — Round 1

Ten slides. Every metric is from the locked single-shot `final_test` reports (frozen commit `5c2b989`, remote tree-equivalent `1e0817b`; holdout window `2026-09-28T10:16:55Z` to `2026-11-23T10:16:55Z`; `12,952` posts; `426` creators; `43` unseen creators; `0` unseen creators in training).

## Slide 1 — Title

- Spend It Right (EnCode 2027).
- Four decision-focused ML agents + exact HiGHS MILP + grounded FastAPI orchestrator.
- One-line promise: choose creators with calibrated downside, trend context, and fraud protection.

## Slide 2 — Problem

- Creator budgets are set with point guesses and follower counts.
- Three failure modes: over-optimistic view estimates, hidden manipulation, and ungrounded numbers in memos.
- Constraint: subscriber counts must never be model features.

## Slide 3 — Solution and Architecture

- Agent 1: Influencer Intel with Adaptive Split CQR `[q10, q90]`.
- Agent 2: Trend Scout ranked rising topics.
- Agent 3: Campaign Auditor risk score and hinged fraud weight `w_audit`.
- Agent 4: exact HiGHS MILP with Poisson delivery probability and hard constraints.
- FastAPI orchestrator with `verify_grounded_numbers` blocks hallucinated numbers.

## Slide 4 — Locked `final_test`: Influencer Intel

- `4/4` `clear_win` slices across seen and `43` unseen creators.
- `seen_post`: MAE `0.9120` vs `0.9919`, width `-7.15%`.
- `seen_plan`: MAE `0.9609` vs `0.9919`, width `-1.81%`.
- `unseen_43_full`: MAE `0.8493` vs `0.9448`, width `-10.33%`.
- `unseen_43_3post`: MAE `0.9267` vs `0.9448`, width `-2.83%`.
- Overall coverages `78.84%–79.22%` (4/4 in band).

## Slide 5 — Locked `final_test`: Trend Scout and Campaign Auditor

- Trend Scout: `3.5 / 10` hits (`+0.3960` Spearman) vs `1.0 / 10` last-month baseline (`-0.4984` Spearman) and `2.0 / 10` random; 4 weekly dates, 60 clean topics.
- Campaign Auditor: `7.10 / 10` hits, `F1 0.710`, `88.4%` accuracy; unseen `90.62%` accuracy / `66.67%` recall; jump baseline `2.25 / 10`, `F1 0.225`.
- VPL ablation: spike recall `31.67%` vs `8.33%` (`3.8x`) with `model_full` over `model_views_only`.

## Slide 6 — Locked `final_test`: Spending Plan MILP

- Clean All: `7.26M` views (`+808.37%` / `9.08x` vs `799k` baseline, `5/5` wins).
- Clean Gaming: `7.66M` views (`+675.39%`, `5/5` wins).
- 20% Altered Stress: `6.05M` views, `₹41,000` wasted (`2` altered) vs Auditor OFF `4.30M`, `₹13,71,000` wasted (`13` altered).
- Fraud shield effect: `-97.0%` wasted spend (`₹13,30,000` saved) and `+40.8%` views.
- Dynamic budgets: `0` violations at `₹10L` and `₹6L`; `₹6L`: `0` mega creators, max spend `₹1,20,000` on `5/5` dates.

## Slide 7 — Product Demo (Leadbay x Apple UI)

- Leadbay x Apple workspace: Plan, Trends, Audit tabs.
- Brief: `Budget gaming headset under 3000 INR`.
- Live budget switch `₹10L` to `₹6L`; `0` violations.
- Creator roster with CQR forecast track and expandable evidence.
- Executive memo checked by the numeric grounding verifier.

## Slide 8 — Honest Failure Disclosures

- Unseen band dips below `75%`: `10k-49,999` `74.86%`, `50k-249,999` `69.35%`.
- `unseen_43_3post` is a thin win: CI low `+0.0003`.
- Auditor `spike` recall is `31.67%`; `2` altered creators, `₹41,000` wasted remain in stress.
- Risk aversion costs `-1.96%` upside on `clean_gaming` (`7.66M` vs `7.81M`).

## Slide 9 — Leak-Free v2 Roadmap

- v1 stays frozen at `e0f5e63`; no retune after opening `final_test`.
- Tune strictly on `train`/`tuning` with 5-fold creator-disjoint CV.
- Four upgrades: creator-inverse-weighted Split CQR; rule-compliant hierarchical Mondrian CQR without `subscriber_count`; locally normalized conformity scores; worst-band CV gate.

## Slide 10 — Close

- Ask: pilot the planner on a live creator budget.
- Links: `docs/TECHNICAL_REPORT.md`, `docs/CALIBRATION_AND_ROADMAP.md`, `docs/CODE_FREEZE.md`.
- Reproduce: `python3 src/pipeline/train_artifacts.py`, `python3 -m pytest -v` -> `113 passed`.
