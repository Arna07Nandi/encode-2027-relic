# Code Freeze (Task #15)

- Declared (UTC): `2026-12-26T09:54:00Z`
- Frozen commit (`git rev-parse HEAD`): `5c2b989b6065e7fcb7bb228591d780009c940653`
- Frozen parent / remote `main` tip before Task #15: `415cb69cd5573a4f44610b220408613534f74d8a`
- Pre-freeze test run: `python3 -m pytest -v` -> `110 passed, 4 warnings in 31.77s`
- `qa_dashboard.png`: absent. Tracked working tree: clean. (`temporal/` is a pre-existing local scratch folder; it is not tracked or pushed.)

## Dataset split boundaries (`data/splits.json`, seed 42)

| Boundary | UTC |
| --- | --- |
| train end (exclusive) | `2026-08-03T10:16:55Z` |
| tuning start | `2026-08-03T10:16:55Z` |
| tuning end (exclusive) | `2026-09-28T10:16:55Z` |
| final_test start (inclusive) | `2026-09-28T10:16:55Z` |
| final_test end (inclusive) | `2026-11-23T10:16:55Z` |
| collection date | `2026-12-23T10:16:55Z` |

- Creators: 426 total = 383 seen + 43 unseen (`unseen_creator_ids`).
- Posts: 100935 total = train 69659, tuning 10502, final_test 12952, excluded_post_anchor 7822.
- final_test posts: seen 11869 (377 creators), unseen 1083 (43 creators).
- `leakage_violations`: 0.

## Frozen core model/solver SHA-256

- `src/models/influencer_intel.py`: `5a1af5c584922c0c43e9c6454d07915f7a8342a70de03053a8ba1009b7c0d8c7`
- `src/models/cqr.py`: `9c5de375c251380bc5c3cddc66e89cdc8af14e51a87d7181238c632bdd0af0ff`
- `src/models/influencer_dropout.py`: `2ab1176045529aa247e77612c43f1a64ddbae63c1429dca5b796e5a1750a4f3a`
- `src/models/trend_scout.py`: `c1a0fac9024a770af595571b68bae1bb9e36f30583835af61235d1fc50ebe46d`
- `src/models/trend_vocab.py`: `77bf446e44868325b5eff9981101ec5d1b0756a27b99c44e041dd594d70c6581`
- `src/models/campaign_auditor_core.py`: `86791cb8b26390efb6f1fb63092590c0b2ff3e39437ba9bc153709d9e536002e`
- `src/models/spending_plan_solver.py`: `9a3d32e7c2d9f50e34ab741cd0829ce9a060bee2aa6a260531bb53a4a0be11e0`
- `src/models/spending_plan_risk.py`: `8e6cdae6cbc7458f9b61ab4cf5041873b35a07efe545ecaacb5fee5f9a72f053`

## Frozen artifacts (`artifacts/*.joblib`, not committed)

- Present and evaluated as-is (not regenerated): `influencer_post.joblib`, `influencer_plan.joblib`, `trend_scout.joblib`, `campaign_auditor.joblib`, `date_cache.joblib`; `manifest.json` generated `2026-12-25T15:46:15Z`.
- Manifest scope: `final_test_posts_loaded: 0`, `unseen_posts_loaded: 0`, `unseen_creators_excluded: 43`, `seen_creators: 383`, `seen_posts_loaded: 73102`, `max_post_published_at_utc: 2026-09-28T10:15:14Z`.
- Trained strictly on seen `train` data: post model 64132 train / 11375 cal rows; plan model 49334 train / 9095 cal rows; Trend Scout 60 topics; Campaign Auditor 15 train draws (`seed=2025`, 50 creators, 10 altered).

## Freeze rules for Task #15

1. Zero mutations to `src/models/`, `src/features/`, `src/pipeline/`, `src/api/`, `src/web/`, or `artifacts/`.
2. Single-shot no-tune: after the first `final_test` or unseen-creator metric, no hyperparameter, threshold, stopword, feature, or solver weight is changed.
3. Strict causality: view-target features use only history at or before `published_at - 7 days`; planning/trends/auditing use only history strictly before the plan/eval date.
4. No refit on `final_test` or `unseen_creator_ids`. The Campaign Auditor `views_only` ablation is fit only on seen `train` draws (`seed=2025`).
5. Every new or modified file is strictly under 7000 bytes; JSON reports are compact.
