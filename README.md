# Spend It Right (EnCode 2027)

Four decision-focused ML agents, an exact HiGHS MILP planner, a zero-hallucination grounded FastAPI orchestrator, and a Leadbay x Apple static dashboard.

## Quickstart (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/pipeline/train_artifacts.py
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
python -m pytest -v
```

## Quickstart (Linux/macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/pipeline/train_artifacts.py
python3 -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
python3 -m pytest -v
```

`python3 -m pytest -v` -> `113 passed` (includes the frozen-hash lock test).

## Locked Single-Shot `final_test` Scorecard

- Frozen commit `5c2b989` (remote tree-equivalent `1e0817b`), single-shot, no retune (`refit_on_final_test: false`).
- Holdout window: `2026-09-28T10:16:55Z` to `2026-11-23T10:16:55Z`; `12,952` posts; `426` creators including `43` unseen creators.
- Integrity: `0` unseen creators in training, `0` unseen posts loaded in training, `0` final_test posts loaded in training, `0` MILP constraint violations.

| Agent | Locked `final_test` result |
| --- | --- |
| Agent 1 (Influencer Intel) | 4/4 `clear_win` slices: `seen_post` MAE `0.9120` vs `0.9919`, `-7.15%` width; `seen_plan` `0.9609` vs `0.9919`, `-1.81%`; `unseen_43_full` `0.8493` vs `0.9448`, `-10.33%`; `unseen_43_3post` `0.9267` vs `0.9448`, `-2.83%`. Overall coverages `78.84%–79.22%` (4/4 in band). |
| Agent 2 (Trend Scout) | `3.5 / 10` hits (`+0.3960` Spearman) vs `1.0 / 10` last-month baseline (`-0.4984` Spearman) and `2.0 / 10` random across 4 weekly holdout dates (60 clean topics). |
| Agent 3 (Campaign Auditor) | `7.10 / 10` hits, `F1 0.710`, `88.4%` accuracy; unseen `90.62%` accuracy / `66.67%` recall; vs `2.25 / 10` jump baseline (`F1 0.225`). |
| Agent 4 (Spending Plan MILP) | Clean All `7.26M` views (`+808.37%` / `9.08x` vs `799k` baseline, `5/5` wins); Clean Gaming `7.66M` (`+675.39%`, `5/5` wins); 20% Altered Stress `6.05M` views, `₹41,000` wasted (`2` altered) vs Auditor OFF `4.30M` with `₹13,71,000` wasted (`13` altered): `-97.0%` wasted spend (`₹13,30,000` saved), `+40.8%` views. Dynamic `₹6L` budget: `0` violations, `0` mega creators, max spend `₹1,20,000` on `5/5` dates. |

Honest caveats: two unseen-creator subscriber bands dip below `75%` coverage (`10k-49,999` `74.86%`, `50k-249,999` `69.35%`), `3post` CI barely clears zero (`+0.0003`), Auditor `spike` recall is `31.67%`, and Agent 4 risks `-1.96%` upside on clean gaming. Details in the calibration roadmap.

## YouTube Terms & Derived-Metrics Compliance

- (a) CQR view intervals, anomaly risk scores, and INR rate-card budgets are independent third-party ML estimates. They are NOT official YouTube metrics and NOT Google-approved projections.
- (b) Only public channel and video metadata is used. There is zero private PII and zero protected-attribute profiling.
- (c) Data provenance is public YouTube Data API v3 metadata (see [Data note](docs/DATA_NOTE.md)). Refresh metadata at least every 30 days and follow YouTube API redistribution hygiene before any public release.
- MIT License: [LICENSE](LICENSE). Licensed software is provided as-is under the terms in that file.

## Docs

- [Technical report](docs/TECHNICAL_REPORT.md)
- [Calibration and roadmap](docs/CALIBRATION_AND_ROADMAP.md)
- [Code freeze](docs/CODE_FREEZE.md)
- [Data note](docs/DATA_NOTE.md)
- [Pitch deck outline](docs/PITCH_DECK_OUTLINE.md)
- [Demo script](docs/DEMO_SCRIPT.md)
- [License](LICENSE)
