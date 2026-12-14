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
| 5 | Preprocessing + Sparkov feature engineering + future-leakage check: `src/preprocess.py`, skill `leakage-check` | ✅ Done (2026-12-14) |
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

- 2026-12-14: ULB exact duplicate rows removed before splitting (1,081 rows, 19 of them fraud), so a duplicate cannot sit in both a training and a validation fold. After dedup: train 210,292 rows / 376 fraud, test 73,434 / 97.
- 2026-12-14: No hand-made "night" flag: the night-time fraud pattern was seen in full-data (descriptive-only) EDA, so only hour / hour_sin / hour_cos are given and the models learn it from training data.
- 2026-12-14: Scaling, imputation, one-hot encoding and resampling are not in preprocessing; they go inside the model pipelines (fit on training folds only).

## Features (for the report)

- **ULB (32)**: V1–V28, `log_amount` = log(1+Amount), `hour`, `hour_sin`, `hour_cos` (from Time mod 86,400 s).
- **Sparkov (17 numeric + 1 categorical)**:
  - Transaction: `log_amt`, `hour`, `hour_sin`, `hour_cos`, `day_of_week`, `category` (14 levels, one-hot in the pipeline).
  - Card holder: `age` at transaction, `gender_male`, `log_city_pop`, `distance_km` (haversine, holder to merchant).
  - Card history (strictly earlier transactions of the same card; same-second rows excluded; no label): `is_first_txn`, `log_secs_since_prev` (capped at 30 days), `n_txn_1h`, `n_txn_24h`, `n_txn_7d`, `amt_sum_24h`, `card_mean_amt_past`, `amt_to_card_mean`.
  - Dropped: names, street, city, state, zip, job, trans_num, merchant (693 levels), raw coordinates, dob (→ age), `unix_time`.
  - Train medians, fraud vs legit: `amt_to_card_mean` 5.16 vs 0.67, `amt_sum_24h` 1,674 vs 171, `log_amt` 5.99 vs 3.88 (`results/preprocess/sparkov_feature_stats_train.csv`).
- **Leakage check** (`.claude/skills/leakage-check`): label isolation; brute-force recompute of 2,386 rows incl. 88 same-second ties and every card's first two rows (0 mismatches); future perturbation at the time median and at the train/test boundary (all 1,296,675 train-period rows unchanged when test-period data is altered); processed files match: ALL PASS. ULB has no conflicting-label duplicates. ULB `hour` is a relative hour (the clock time of Time = 0 is unknown). A deliberately injected leak (`closed="both"`) is caught.

## Key EDA facts (for the report)

- ULB: 284,807 rows, 492 fraud (0.173%), 48 h, 0 missing, 1,081 duplicate rows. Time split: train 211,041 rows / 394 fraud (0.187%), test 73,766 / 98 (0.133%). Fraud median amount 9.25 vs legit 22.0. Most correlated with fraud on the train part: V17, V14, V12, V10 (negative). TimeSeriesSplit is row-based, so a few same-`Time` rows can straddle a fold boundary (no effect on fraud counts).
- Sparkov: 1,852,394 rows, 9,651 fraud (0.521%); train 0.579%, test 0.386% (drift). 999 cards, 693 merchants, 14 categories. Fraud median amount 390.0 vs legit 47.24. Fraud concentrated 22:00–03:59 (≈1.3–2.6% vs ≈0.1% otherwise) and in shopping_net, misc_net, grocery_pos. 98.3% of test cards also appear in train. Category/hour/age breakdowns in `results/eda/sparkov/` use train+test and are descriptive only.

## Next step

Baselines: 11 algorithms with TimeSeriesSplit(5) CV on train + one final test evaluation, per AGENTS.md §4.
