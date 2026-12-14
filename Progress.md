# Progress

Due: **2026-12-19 23:59** (Brightspace). Rules and plan: see `AGENTS.md`.

## Status

| # | Step | Status |
|---|---|---|
| 0 | Read assignment, choose topic (credit card fraud detection) | ✅ Done (2026-12-13) |
| 1 | Plan: datasets, 11 algorithms, evaluation protocol, bonus parts | ✅ Done (2026-12-13/14) |
| 2 | Setup: git repo, `.gitignore`, conda env, `requirements.txt`, Kaggle API check, `AGENTS.md`, subagents | ✅ Done (2026-12-14) |
| 3 | Download data (ULB from OpenML, Sparkov from Kaggle) | ⏳ Todo |
| 4 | EDA: statistics, class ratio, time range, per-fold fraud counts | ⏳ Todo |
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

## Next step

Write data download script (ULB via OpenML, Sparkov via Kaggle) → EDA.
