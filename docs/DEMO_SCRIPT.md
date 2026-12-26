# 3-Minute Live Demo Script (180 seconds)

Start the app with `python3 -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000`, then open `http://127.0.0.1:8000`. Pre-open the browser at 1280px width and keep the `Plan` tab selected.

## 0:00–0:30 — Scope and first plan

- **Action:** Point to the top bar: `Spend It Right`, tabs `Plan` / `Trends` / `Audit`, and the scope badge `final_test locked`.
- **Action:** In the brief box keep `Budget gaming headset under 3000 INR`. Confirm Budget shows `₹10,00,000` (`₹10L` chip active). Click `Optimize`.
- **Narration:** "This is the Leadbay x Apple campaign studio. `final_test` is locked and excluded from every model. I am running the brief at a ₹10 lakh budget. The solver uses the CQR downside floor, trend context, and the auditor shield."
- **Expected view:** Four KPI cards appear: Spend, Expected Views, 80% Downside Floor, Allocation. The Creator roster renders below.

## 0:30–1:10 — Budget switch, CQR track, grounded memo

- **Action:** Click the `₹6L` budget chip. Wait for the roster to refresh.
- **Action:** Point to the Allocation KPI: mega creators move from `2` to `0`, and the Spend card shows `0 violations`. Confirm max creator spend is at most `₹2,10,000` (the 35% cap at `₹6L`).
- **Action:** Click the first Creator roster row to expand it. Point to `CQR 80% lift bounds (log)`, `Brief relevance`, and `Risk score` with `p90`.
- **Action:** Click the `Executive Memo` summary to expand it. Point to the `Numeric grounding verified` badge.
- **Narration:** "The same brief at ₹6 lakh drops mega creators from 2 to 0 with 0 violations. Each funded creator shows the CQR 80% forecast track from floor to expected. The memo is checked by the numeric grounding verifier, so every number comes from the live API."

## 1:10–1:55 — Trend Scout and Campaign Auditor

- **Action:** Click the `Trends` tab. Show the `Rising topics` list with the clean top ranks. Point to the `topics scored · rising · 4w counts` line.
- **Action:** Click the `Audit` tab. Click the `20% Fraud Simulation` segment. Wait for `Signal audit` to load.
- **Action:** Show the summary line (`screened · flagged · altered`). Click one flagged creator row to expand the evidence. Point to `Spike`, `Deletion`, and `Topic swap` evidence lines and probabilities.
- **Narration:** "Trend Scout ranks rising topics from history strictly before the plan date. Campaign Auditor screens creator signals. In the 20% fraud simulation, the auditor exposes spike, deletion, and topic-swap evidence rows. The MILP then down-weights or excludes flagged creators."

## 1:55–2:35 — Locked single-shot `final_test` results

- **Action:** Return to the `Plan` tab. Show the locked scorecard and read the headline numbers.
- **Narration:** "On the locked single-shot holdout: Influencer Intel wins 4/4 slices across seen and 43 unseen creators. Trend Scout scores 3.5 hits out of 10 vs 1.0 for the last-month baseline. Campaign Auditor scores 7.10 out of 10 with 3.8x spike recall from VPL features. The clean MILP plan reaches 7.26M views, 9.08x the baseline. Under 20% altered pools, the auditor shield cuts wasted fraud spend by 97.0% — saving ₹13,30,000 — and raises stress views by 40.8%, with 0 violations at ₹10 lakh and ₹6 lakh."
- **Expected view:** Keep `docs/TECHNICAL_REPORT.md` open in a side window for the tables if needed.

## 2:35–3:00 — Honest caveats and roadmap

- **Action:** Show the README caveats section or `docs/CALIBRATION_AND_ROADMAP.md`.
- **Narration:** "Two unseen subscriber bands dip below target: 74.86% on 10k-49,999 and 69.35% on 50k-249,999. The 3-post slice CI low is +0.0003. Spike recall is 31.67%, and risk aversion costs 1.96% upside on clean gaming. We disclose these openly. For v2, tuned only on train and tuning, we will add creator-inverse weighting, rule-compliant hierarchical Mondrian CQR without subscriber counts, locally normalized conformity scores, and a worst-band CV gate. Thank you."
- **Action:** Stop the server in the terminal with `Ctrl+C`.
