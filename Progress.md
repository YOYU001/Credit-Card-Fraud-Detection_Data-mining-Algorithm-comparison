# Progress

Due: **2026-12-19 23:59** (Brightspace). Rules and plan: see `AGENTS.md`.

## Status

| # | Step | Status |
|---|---|---|
| 0 | Read assignment, choose topic (credit card fraud detection) | ✅ Done (2026-12-13) |
| 1 | Plan: datasets, 11 algorithms, evaluation protocol, bonus parts | ✅ Done (2026-12-13/14) |
| 2 | Setup: git repo, `.gitignore`, conda env, `requirements.txt`, Kaggle API check, `AGENTS.md`, subagents | ✅ Done (2026-12-14) |
| 3 | Download data (ULB and Sparkov from Kaggle): `src/download_data.py` | ✅ Done (2026-12-14) |
| 4 | EDA: statistics, class ratio, time range, per-fold fraud counts: `src/eda.py` → `results/eda/` | ✅ Done (2026-12-14) |
| 5 | Preprocessing + Sparkov feature engineering + future-leakage check | ⏳ Todo |
| 6 | Baselines: 11 algorithms with TimeSeriesSplit CV + test | ⏳ Todo |
| 7 | Advanced: imbalance methods, threshold/cost, shuffled-vs-time CV experiment, overfitting analysis | ⏳ Todo |
| 8 | Case studies (TP/TN/FP/FN), feature importance | ⏳ Todo |
| 9 | Stacking (last experiment) | ⏳ Todo |
| 10 | (Optional) PaySim as 3rd dataset | ⏳ Todo |
| 11 | Write report (2–4 pages) + AI usage statement | ⏳ Todo |

## Decision log

- 2026-12-13: Topic = credit card fraud detection; individual project; both bonus parts (≥5 algorithms comparison + advanced analytics).
- 2026-12-13: Datasets = ULB (main) + Sparkov (readable features). PaySim only if ahead of schedule.
- 2026-12-13: Inner CV = TimeSeriesSplit, not StratifiedKFold; all 5 mitigations for unequal fold fraud ratios are applied.
- 2026-12-13: Stacking is the final experiment; a "no improvement" result is acceptable.
- 2026-12-14: Sparkov train+test concatenated to compute cumulative features (no label used); models train only on the train period.
- 2026-12-14: Kaggle access via `KAGGLE_API_TOKEN` in `.env`; connection verified (HTTP 200, Sparkov files listed).
- 2026-12-14: Conda env `data_mining_final_project` (Python 3.11); package versions pinned in `requirements.txt`, all imports verified.

- 2026-12-14: ULB downloaded from Kaggle, not OpenML: the OpenML copy (id 1597) has no `Time` column.
- 2026-12-14: Sparkov time column = `trans_date_trans_time`. `unix_time` is shifted by 2556/2557 days and steps backwards in time 559 times within cards; it is not used for ordering or as a feature. 44 same-second transactions within a card.
- 2026-12-14: Every TimeSeriesSplit validation fold has ≥ 30 frauds for n_splits = 3, 4 and 5 on both datasets (ULB minimum 31 at n_splits=5), so **n_splits = 5** can be kept.

## Key EDA facts (for the report)

- ULB: 284,807 rows, 492 fraud (0.173%), 48 h, 0 missing, 1,081 duplicate rows. Time split: train 211,041 rows / 394 fraud (0.187%), test 73,766 / 98 (0.133%). Fraud median amount 9.25 vs legit 22.0. Most correlated with fraud on the train part: V17, V14, V12, V10 (negative). TimeSeriesSplit is row-based, so a few same-`Time` rows can straddle a fold boundary (no effect on fraud counts).
- Sparkov: 1,852,394 rows, 9,651 fraud (0.521%); train 0.579%, test 0.386% (drift). 999 cards, 693 merchants, 14 categories. Fraud median amount 390.0 vs legit 47.24. Fraud concentrated 22:00–03:59 (≈1.3–2.6% vs ≈0.1% otherwise) and in shopping_net, misc_net, grocery_pos. 98.3% of test cards also appear in train. Category/hour/age breakdowns in `results/eda/sparkov/` use train+test and are descriptive only.

## Next step

Preprocessing + Sparkov feature engineering (leakage-safe, no label) + automated future-leakage check.
