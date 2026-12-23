# Repository Guardrails (EnCode 2027)

## Non-Negotiable Rules
1. Never modify, weaken, or skip files under `eval/` or `tests/` to make checks pass unless explicitly instructed.
2. Never hardcode dummy data, mock API outputs, or fabricated benchmark metrics in production code.
3. Never commit secrets, API keys, or `.env` files. Read all credentials strictly from environment variables.
4. Keep edits scoped to the single requested module. Do not refactor unrelated files.
5. After every code change, run the relevant test or verification command and report the exact unfiltered output.
6. Prefer deterministic validation and explicit error handling over silent fallbacks.

## EnCode 2027 ("Spend It Right") Hard Invariants
- Single result metric (`viewCount`) throughout; strict temporal splits (last 8 weeks = final test, prior 8 weeks = tuning, earlier = training; for single-snapshot data, anchor the final test end date at `collection_date - 30 days`).
- 10% of creators held out randomly (fixed seed) from both training and tuning as unseen creators.
- Zero future leakage: prediction on date t may only use posts published before t (and at least 7 days before t for final metrics on single-snapshot data).
- Follower/subscriber counts may ONLY be used for the rate card and Most-Followed baseline, NEVER as ML model features.
- Plan-date predictions must NOT use future captions or future upload schedules.
- Spending plan hard constraints: total spend <= budget, >= 4 creators, <= 2 creators with >= 1,000,000 followers, <= 3 posts per creator, <= 35% of budget per creator.
- LLM must never invent numbers; every number reported must come from trained models, data, or the planner, and LLM token usage, cost, and latency must be logged per plan.
- All splits, training, and evaluations must use fixed random seeds and be reproducible via one command.
