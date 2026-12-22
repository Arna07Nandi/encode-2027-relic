# Repository Guardrails (EnCode 2027)

## Non-Negotiable Rules
1. Never modify, weaken, or skip files under `eval/` or `tests/` to make checks pass unless explicitly instructed.
2. Never hardcode dummy data, mock API outputs, or fabricated benchmark metrics in production code.
3. Never commit secrets, API keys, or `.env` files. Read all credentials strictly from environment variables.
4. Keep edits scoped to the single requested module. Do not refactor unrelated files.
5. After every code change, run the relevant test or verification command and report the exact unfiltered output.
6. Prefer deterministic validation and explicit error handling over silent fallbacks.
