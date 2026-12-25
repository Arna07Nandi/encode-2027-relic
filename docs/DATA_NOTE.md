# Data Note - EnCode 2027 ("Spend It Right")

Day 3 checkpoint data note. Generated deterministically by `src/data/prepare_splits.py`.

## 1. Data source

- Source: public YouTube channel and video metadata collected with the YouTube Data API v3 (search, channels, playlistItems, videos endpoints).
- Collection date (UTC): 2026-12-23T10:16:55Z (source field: `collection_date_latest`).
- Collection date window (UTC): 2026-12-23T08:48:42Z to 2026-12-23T10:16:55Z across 2 batch(es).
- Metric: single target metric `viewCount` throughout.

## 2. Licence and API compliance

- Data is retrieved through the YouTube Data API v3 under the YouTube API Services Terms of Service and Developer Policies.
- Only public metadata fields are stored (channel and video titles, descriptions, tags, durations, timestamps, and public statistics).
- No video or audio content is downloaded, and no private user data is collected.
- The API key is read from the environment or a local `.env` file and is never written to the dataset, logs, or repository.
- The dataset is used for research and competition work; attribution to YouTube remains with YouTube and the original creators.

## 3. Dataset size

| Item | Value |
| --- | --- |
| Creators | 426 |
| Posts | 100935 |
| Seen creators (train/tuning allowed) | 383 |
| Unseen creators (held out) | 43 |

### Domain breakdown

| Domain | Creators |
| --- | --- |
| gaming_tech | 281 |
| lifestyle | 145 |

### Subscriber band breakdown

| Subscriber band | Creators |
| --- | --- |
| <10k | 90 |
| 10k-49,999 | 90 |
| 50k-249,999 | 73 |
| 250k-999,999 | 86 |
| 1M+ | 87 |

## 4. Temporal splits

- Anchor (UTC): 2026-11-23T10:16:55Z = latest collection date minus 30 days.
- Final test window (8 weeks): [2026-09-28T10:16:55Z, 2026-11-23T10:16:55Z] (inclusive).
- Tuning window (8 weeks): [2026-08-03T10:16:55Z, 2026-09-28T10:16:55Z) (start inclusive, end exclusive).
- Train window: strictly before 2026-08-03T10:16:55Z.
- Excluded window: strictly after 2026-11-23T10:16:55Z (post-anchor posts are never used for training, tuning, or scoring).

| Split | Window (UTC) | Posts | Creators | Seen posts | Unseen posts |
| --- | --- | --- | --- | --- | --- |
| Train | < 2026-08-03T10:16:55Z | 69659 | 426 | 63486 | 6173 |
| Tuning | [2026-08-03T10:16:55Z, 2026-09-28T10:16:55Z) | 10502 | 396 | 9616 | 886 |
| Final test | [2026-09-28T10:16:55Z, 2026-11-23T10:16:55Z] | 12952 | 420 | 11869 | 1083 |
| Excluded (post-anchor) | > 2026-11-23T10:16:55Z | 7822 | 421 | 7208 | 614 |

### Evaluation plan dates

The first day of each of the first 5 weeks of the final test window is locked as a plan date (`test_start + 7 * i`).

- 2026-09-28T10:16:55Z: eligible creators 349 (seen 313, unseen 36)
- 2026-10-05T10:16:55Z: eligible creators 349 (seen 313, unseen 36)
- 2026-10-12T10:16:55Z: eligible creators 351 (seen 314, unseen 37)
- 2026-10-19T10:16:55Z: eligible creators 354 (seen 318, unseen 36)
- 2026-10-26T10:16:55Z: eligible creators 360 (seen 325, unseen 35)

Eligibility rule: a creator needs at least 3 posts in the 28 days ending 7 days before the plan date. `compute_usual_result` uses the median of the latest 10 allowed posts with a strict 7-day lag.

## 5. Unseen creator holdout

- Random seed: 42
- Unseen ratio: 0.1
- Unseen creators: 43 of 426 (uniformly sampled from the sorted channel_id list with `random.Random(seed)`).
- Unseen creators are never used in training or tuning. Their posts in train and tuning windows are tracked as `unseen_posts` in `splits.json` and must be filtered out when fitting models.

### Complete unseen creator list

- `UC-tqtjQNALfmYAKoj98lTkg` - Awesome Tech HD
- `UC0eYzMXfJxYpzAsoABQJ0wQ` - Madan Gaikwad
- `UC0oI44ZUVCqq4meNOOaKPTQ` - SpawnPoiint
- `UC0rEJ3mwhOTB4Y6ThdDaMIQ` - Miranda Brady
- `UC0uAeNHLLuAovOTHI-aOZiQ` - PC Builder
- `UC4wNKiA5LmE53cXr60s8dGQ` - YyKim
- `UC57RI0wPGjayQGPzCFfOmdg` - Kya Kharide Tech
- `UC5p9pr83Ely8kylP2_bQJaw` - Nisha_judo 
- `UC69X0dojjkYxggvGFDNWt_Q` - Tom's Honest Tips
- `UC8Av1tO-ha143nNYzxmf1Fg` - Pierre Dalati
- `UC9EGeHNUGvFocvu6qbUIMBg` - Get Fit With Rick
- `UC9PBzalIcEQCsiIkq36PyUA` - Digital Foundry
- `UCBPRoPdUwlrK48Fkrp5Y6fA` - EMKWAN REVIEWS
- `UCCbAEXrg2e4VxAm0Wgz4gzg` - Food in Five | Bill
- `UCCya-YUszMuiTAR3lfYMuog` - Mr Perfect Tech
- `UCD0y51PJfvkZNe3y3FR5riw` - Chyrosran22
- `UCD5wIJsjUUVEX8MZhzOlFHg` - AhseymFitness
- `UCEPL07qzVsOcHd3sMUws65g` - Trakin Tech
- `UCFsF0ttMjzaXsMcrFFa3imA` - NindiesAtHome
- `UCIKZgy_FhtAHpNPhSvZ-Jtg` - Richard Duchon
- `UCIM9_5SnN_9Iuot-7wrjfCQ` - fitness_mayankX
- `UCOD8lPSrcmelzjAsRbE4fzg` - Zumba Class
- `UCU9rHRAeSzi--j1jkXQ47RA` - HotandFlashy
- `UCUG__0w_9z0g_o3s1e6X8kQ` - Headmaster Official
- `UCVl6ZdslZz2Zj-34bMJFPbg` - Walk at Home
- `UCZzV1zRj0oLYNv-GBSilJZw` - Pete Matheson
- `UCcaWyZrrxMaTKtVDkexK9Ow` - Nobadaddiction
- `UCe-udlhK-c99taYGHw27bCg` - VSA VLOGS
- `UCfuwnVrJuKnqb-2hQZbctsQ` - Created by Ella
- `UCg8LTugCdsOLuwtd9n0d8kA` - Rowan Row
- `UCi0_2sEpmT6FKn5-y6_W3cA` - Joanna Stern
- `UCl5ONzpjhTgGhReclTt8PeA` - KISHU
- `UClfBRfx8nkUj42XuscR9b4g` - Totally Tubular Jonathan
- `UCntnNj_IIaubD6V9K8N4i2Q` - Kxng
- `UCpKLl6dmc1ffuIbi80h6Mew` - Sam Does Her Best
- `UCpQ34afVgk8cRQBjSJ1xuJQ` - MadFit
- `UCqjwEEdrK8Aww0A249_UJYQ` - The Tech Computers
- `UCsSon23R4x0m8zirDK6003A` - MT Computers
- `UCszwYkMD2fsZq0c4S0Zhxag` - Andreas Home
- `UCuPaJztXnzXcYZL_58kwO7g` - HealthyGirl Kitchen
- `UCurFp1JNysCHvM0RJl33R0Q` - Natalya K
- `UCxKWs9Veh6iGV8KrQvIg5gg` - KRUGA
- `UCxZpiAUuVlcNEEFEFAvNvFw` - ARZOPA

## 6. Audit results

- Leakage violations: 0 (boundary checks plus future-post poisoning checks for each plan date).
- Non-ASCII share reflects emojis in English/Hinglish titles; rate-card: src/models/spending_plan_value.py; final_test and 43 unseen locked

| Split | Shorts (<= 60s) | Shorts share | Non-ASCII titles | Non-ASCII share |
| --- | --- | --- | --- | --- |
| train | 29635 | 42.54% | 30492 | 43.77% |
| tuning | 4772 | 45.44% | 5141 | 48.95% |
| final_test | 5946 | 45.91% | 6407 | 49.47% |
| excluded_post_anchor | 3903 | 49.90% | 3811 | 48.72% |

## 7. Known gaps and limitations

- Single-snapshot cumulative views: view counts are cumulative totals from one snapshot, not an incremental daily time series. Targets are snapshot view counts, not 28-day view gains.
- 30-day anchor and 7-day lag rule: the final test ends 30 days before the latest collection date so outcomes can mature. Predictions may only use posts published at least 7 days before the prediction date; posts after the anchor are excluded from training and scoring.
- Shorts mix: Shorts (duration <= 60 seconds) are included and audited, but the single `viewCount` metric is not normalized or reweighted by video length or format.
- Survivor and active-channel bias: channels were kept only with at least 40 valid posts and at least a 365-day span at collection. Deleted or private videos, inactive channels, and channels with fewer posts are missing, so active creators are over-represented.
