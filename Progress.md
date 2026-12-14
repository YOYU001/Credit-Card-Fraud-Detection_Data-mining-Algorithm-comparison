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
| 6 | Baselines: 11 algorithms with TimeSeriesSplit CV + test: `src/baselines.py`, skill `run-baselines` → `results/baselines/` | ✅ Done (2026-12-14) |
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

- 2026-12-14: Baselines use the natural class ratio (no class weights / resampling); imbalance handling is compared in step 7.
- 2026-12-14: Baseline protocol: TimeSeriesSplit(5) on train → best grid config by mean CV PR-AUC → threshold = max-F1 on pooled OOF scores → refit on full train → test once. ULB validation frauds per fold after dedup: 73, 52, 31, 84, 33 (Sparkov: 1054, 1031, 1091, 1363, 1225).
- 2026-12-14: Training-row caps (random, class ratio kept; validation/test always fully scored): SVM 50k (both datasets), KNN 200k (Sparkov), AdaBoost 300k (Sparkov; depth-3 AdaBoost took 18 min per config on ULB), Autoencoder 300k (Sparkov). MLP = at most 30 epochs, stops earlier when the training loss stops improving (sklearn `tol`, 10 epochs); no validation-based early stopping.
- 2026-12-14: Sparkov `category` one-hot is done before CV with the fixed 14-level category list (stateless); scalers stay in the pipelines.

## Baseline results (step 6, test PR-AUC; CV mean ± std in brackets)

Source: `results/baselines/{ulb,sparkov}/summary.md`. Test prevalence: ULB 0.0013, Sparkov 0.0039.

| Model | ULB | Sparkov |
|---|---|---|
| Logistic Regression | 0.725 (0.701 ± 0.093) | 0.529 (0.593 ± 0.042) |
| Naive Bayes | 0.050 (0.062 ± 0.032) | 0.254 (0.309 ± 0.049) |
| KNN | 0.777 (0.707 ± 0.027) | 0.760 (0.789 ± 0.031) |
| Decision Tree | 0.626 (0.696 ± 0.067) | 0.867 (0.864 ± 0.042) |
| SVM (RBF) | 0.781 (0.647 ± 0.086) | 0.825 (0.853 ± 0.033) |
| Random Forest | 0.794 (0.775 ± 0.047) | 0.950 (0.951 ± 0.019) |
| AdaBoost | 0.765 (0.784 ± 0.052) | 0.927 (0.938 ± 0.016) |
| XGBoost | 0.778 (**0.796** ± 0.043) | **0.968** (**0.970** ± 0.012) |
| MLP | **0.798** (0.767 ± 0.051) | 0.964 (0.965 ± 0.014) |
| Isolation Forest | 0.068 (0.172 ± 0.178) | 0.230 (0.297 ± 0.073) |
| Autoencoder | 0.090 (0.175 ± 0.193) | 0.208 (0.263 ± 0.052) |

Observations:
- Ensembles of trees and the MLP lead on both datasets; Sparkov scores are much higher, plausibly thanks to the card-history features (to be checked with SHAP + a remove-history-features ablation in step 8; Sparkov is simulated, so its fraud pattern may also simply be easier).
- On ULB the top 6 models are within 0.033 test PR-AUC (MLP 0.798 … AdaBoost 0.765), the same order as the CV stds (≈0.03–0.09; KNN 0.027): no clear winner with only 97 test frauds.
- Sparkov per-fold CV PR-AUC: fold 5 > fold 1 for all 11 models; monotone non-decreasing for DT, KNN, XGBoost, MLP; SVM, RF, AdaBoost nearly so (dips ≤ 0.0006). NOT purely a data-size effect: SVM (50k), KNN (~200k), AdaBoost and AE (300k from fold 2) train on capped rows, and validation prevalence also rises (0.49% → 0.63% in fold 4). A clean data-size effect needs the step-7 learning curves (fixed validation set).
- ROC-AUC is misleading: Naive Bayes on ULB has ROC-AUC 0.962 but PR-AUC 0.050; accuracy is ≥ 0.98 for every model (≥ 0.99 for all but ULB Naive Bayes).
- Unsupervised detectors are far below supervised ones; unstable across folds on ULB.
- Threshold transfer problem: the max-F1 threshold chosen on pooled OOF scores gives Isolation Forest on ULB 0 TP on test (P = R = 0). Step 7 compares threshold rules (per-fold stability, cost-based, alert-rate) using the saved scores in `data/predictions/`.
- Each result json stores a protocol fingerprint (grid, caps, data hash, fixed estimator params, seed, folds, threshold rule) and per-fit convergence info. Convergence: MLP hits the 30-epoch cap on ULB (refit + 4/5 folds) and in Sparkov folds 1–3 (refit stopped at 20 epochs); the ULB autoencoder hits its 100-epoch cap in 4/5 folds; LR and SVM converged everywhere (report MLP as a fixed training budget). ULB was re-run with this code version for consistency, giving identical numbers to the first run. Sparkov was not retrained: its jsons only had the extended protocol fingerprint written in afterwards (same code and data as the run; values verified by QA against the saved predictions). Autoencoder early stopping uses a random 10% of the normal training-fold rows (not time-ordered; no validation/test data). Naive Bayes probabilities saturate (threshold = 1.0): watch ties in step 7 (first-run log kept as `logs/baselines_ulb_v1.log`, git-ignored).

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
- Step-6 diagnostics (`src/diag_step6.py` → `results/baselines/diagnostics_step6.json`, user questions 2026-12-14):
  - Autoencoder trains on normal rows only: ULB fold 1 has 35,052 rows (103 fraud); the inner MLPRegressor saw 34,949 = the normal rows, target = input. (The StandardScaler in front of it is fit on all training-fold rows incl. 0.3% fraud; negligible.)
  - LR on Sparkov (test 0.529) is underfitting, not a preprocessing bug: scaler + 14-column one-hot are in place (every row sums to 1), train PR-AUC ≈ test. On CV fold 5 (train 400k stratified subsample, validation = fold 5, test unused): plain LR 0.618, unscaled 0.573, LR + per-feature splines 0.846, LR + splines + category × numeric interactions 0.945 (XGBoost step 6: 0.980). The fraud signal is non-linear (night hours, high amounts within specific categories), which a linear model cannot express. All LR variants converged (lbfgs, no warnings; the unscaled one needed 2,191 iterations). Scaling check on a random 200k training rows: max |mean| 0.004, std 0.97–1.23. The interaction design was looked at on fold 5 only; if it ever becomes an official model, its CV is slightly optimistic.
  - SVM on ULB, test 0.781 vs CV 0.647 comes mainly from period differences plus PR-AUC noise; the subsampling explains only a small part. Refitting on 10 different 50k subsamples gives a test score of 0.757 ± 0.008. Per CV fold over the same 10 subsamples, the fold mean ± std is 0.692 ± 0 (fold 1 has fewer than 50k rows, so no subsampling), 0.776 ± 0.013, 0.693 ± 0.039, 0.553 ± 0.054 and 0.616 ± 0.014. The CV mean over all seeds is 0.666. The validation periods differ a lot in difficulty for an RBF-SVM trained on 50k rows: the test score is about fold-2 level, and folds 4–5 are hard (for the other supervised models fold 4 = 0.72–0.83). With only 97 test frauds the test PR-AUC is noisy: the bootstrap 95% CI is 0.704–0.852 (test sampling only, not time-blocked). The saved 0.781 (refit seed 142) is above all 10 diagnostic seeds, so it is slightly lucky.
- Sparkov: 1,852,394 rows, 9,651 fraud (0.521%); train 0.579%, test 0.386% (drift). 999 cards, 693 merchants, 14 categories. Fraud median amount 390.0 vs legit 47.24. Fraud concentrated 22:00–03:59 (≈1.3–2.6% vs ≈0.1% otherwise) and in shopping_net, misc_net, grocery_pos. 98.3% of test cards also appear in train. Category/hour/age breakdowns in `results/eda/sparkov/` use train+test and are descriptive only.

## Next step

Step 7 (advanced): imbalance methods (class_weight, undersampling, SMOTE, ADASYN inside imblearn pipelines) on selected models; threshold rules incl. cost-based (from saved OOF/test scores); shuffled StratifiedKFold vs TimeSeriesSplit on Sparkov; learning curves.

Step 8 (planned, user request 2026-12-14): case studies (TP/TN/FP/FN) + SHAP, PLUS a feature-group ablation on Sparkov: re-run the top models (XGBoost, RF, MLP, LR) with the 8 per-card history features removed (`is_first_txn` … `amt_to_card_mean`), same protocol, and report the PR-AUC drop. SHAP alone cannot prove the history features cause the high Sparkov scores (Sparkov is simulated, its fraud pattern may be simple from amount/hour/category alone).
