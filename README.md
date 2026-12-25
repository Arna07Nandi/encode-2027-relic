# Spend It Right (EnCode 2027)

Four decision-focused ML agents, an exact HiGHS MILP planner, a zero-hallucination grounded orchestrator, and a Warm Soft Minimalist dashboard.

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

## Tuning benchmarks

| Benchmark | Metric | Value |
| --- | --- | --- |
| Trend Scout | topics | 60 |
| Trend Scout | mean hits/10 | 3.6 |
| Trend Scout | mean Spearman | 0.2569447492717173 |
| Influencer post_full_history_dropout | MAE | 0.9416843966615299 |
| Influencer post_full_history_dropout | coverage | 0.7730511316010059 |
| Influencer unseen_5fold_full_history_dropout | MAE | 0.9553549276770535 |
| Influencer unseen_5fold_3post_coldstart_dropout | MAE | 1.0002313140218742 |

`final_test` and the 43 unseen creators remain locked until Code Freeze.
```