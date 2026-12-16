# Progress

Due: **2026-12-19 23:59 US time** (Brightspace) = 2026-12-20 in Taiwan, where the user works. Rules and plan: see `AGENTS.md`.

## Status

| # | Step | Status |
|---|---|---|
| 0 | Read assignment, choose topic (credit card fraud detection) | ✅ Done (2026-12-13) |
| 1 | Plan: datasets, 11 algorithms, evaluation protocol, bonus parts | ✅ Done (2026-12-13/14) |
| 2 | Setup: git repo, `.gitignore`, conda env, `requirements.txt`, Kaggle API check, `AGENTS.md`, subagents | ✅ Done (2026-12-14) |
| 3 | Download data (ULB and Sparkov from Kaggle): `src/download_data.py` | ✅ Done (2026-12-14) |
| 4 | EDA: statistics, class ratio, time range, per-fold fraud counts: `src/eda.py` → `results/eda/` | ✅ Done (2026-12-14) |
| 5 | Preprocessing + Sparkov feature engineering + future-leakage check: `src/preprocess.py`, skill `leakage-check` | ✅ Done (2026-12-14) |
| 6 | Baselines: 11 algorithms with TimeSeriesSplit CV + test: `src/baselines.py`, skill `run-experiments` (was `run-baselines`) → `results/baselines/` | ✅ Done (2026-12-14) |
| 7 | Advanced: imbalance methods, threshold/cost, shuffled-vs-time CV experiment, learning curves: `src/imbalance.py`, `src/thresholds.py`, `src/cv_shuffle.py`, `src/learning_curves.py` | ✅ Done (2026-12-14) |
| 8 | Final model + cost sensitivity, SHAP / permutation importance, case studies (TP/TN/FP/FN, largest FN), history-feature ablation: `src/final_model.py`, `src/ablation.py` | ✅ Done (2026-12-14) |
| 9 | Stacking (last experiment) | ✅ Done (2026-12-15) |
| 10 | PaySim as 3rd dataset, full version (user decision 2026-12-15): download, EDA, preprocessing + leakage check, step 6–9 experiments, balance-column demo: `src/eda_paysim.py`, `src/preprocess.py`, skill `leakage-check` (`check_paysim_leakage.py`) | ✅ Done |
| 11 | Write report (2–4 pages) + AI usage statement | ✅ Short report (4-page body + appendices) in Chinese and English, Word + PDF: `report/report_short_zh.*`, `report/report_short_en.*`; full results report in Chinese and English: `report/report_full_zh.*`, `report/report_full_en.*` (built by `src/build_full_report.py`, `--lang en` for English). Only `report/report_full_en.pdf` is on GitHub (2026-12-16) |

## Decision log

- 2026-12-13: Topic = credit card fraud detection; individual project; both bonus parts (≥5 algorithms comparison + advanced analytics).
- 2026-12-13: Datasets = ULB (main) + Sparkov (readable features). PaySim only if ahead of schedule.
- 2026-12-15 (user): PaySim is added as the 3rd dataset in the full version (all 11 algorithms and the step 7–9 experiments), before the report, because a reduced version would not be comparable.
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
- 2026-12-14: **Final model** (fixed before any case study, user request): XGBoost (step-6 best params, max_depth 8), natural class ratio, decision = cost-minimising global threshold at C_a = 5 chosen on OOF scores (`cost_global`). Kept the simple score threshold as the main rule; the amount-aware rule (score × amount) is reported next to it in the sensitivity analysis. Reasons are a priori or validation-based: best or near-best CV PR-AUC; no large CV gain from rebalancing (7a); the cost rule targets the business objective, with C_a = 5 assumed in advance. The 7b rule comparison was scored on test, so the report must call it a post-hoc confirmation, not the basis of the choice. The threshold value comes from OOF only.
- 2026-12-14 (user): ULB keeps the cost_global rule; the amount-aware rule is only a post-hoc observation / future direction in the report.
- 2026-12-15: Stacking (step 9) set-up per user request: diverse bases (XGBoost + MLP + Autoencoder), meta-learner trained on OOF scores only, compared with the best single model. Result: small consistent gain on Sparkov, none reliable on ULB; the final model stays XGBoost.
- 2026-12-16 (user): GitHub shows only the full English report PDF (`report/report_full_en.pdf`, linked at the top of README.md); every other file in `report/` (drafts, Chinese versions, Word files, Markdown sources, which contain the author's name) is git-ignored and kept locally. README rewritten as a portfolio page (key results, figures, methods, reproduce commands).
- 2026-12-16: Short report body fitted to 4 pages without smaller type or margins: table/figure keep-with-next, column-width hints (`<!-- widths: ... -->` in `src/md_to_docx.py`), a 4 pt spacer after tables, and three small cuts (MLP .798 sentence in Section 4, "so the final model stays XGBoost" in Table 4, shorter SVM footnote).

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
- Ensembles of trees and the MLP lead on both datasets; Sparkov scores are much higher, partly thanks to the card-history features. The step-8 ablation shows they are worth .076–.094 test PR-AUC, but without them Sparkov is still easier (.87–.89), since it is simulated.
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

## Step 7 results (advanced)

Code: `src/runner.py` (shared fit/CV, extracted from `baselines.py`; ULB lr/nb/xgb re-run gave identical json and bit-identical npz), `src/imbalance.py`, `src/thresholds.py`, `src/cv_shuffle.py`, `src/learning_curves.py`; skill `run-experiments`. Outputs under `results/{imbalance,thresholds,cv_shuffle,learning_curves}/`.

**7a Imbalance handling**: LR, RF, XGBoost and MLP, with step-6 best hyperparameters held fixed. Methods:
- class weight: balanced sample weights;
- RandomUnderSampler, SMOTE, ADASYN: ratio 1:10, inside an imblearn Pipeline after StandardScaler.

Same protocol as step 6. CV PR-AUC, with the change from "none" in brackets (computed from unrounded values):

| Model | ULB none | weight | under | SMOTE | ADASYN | Sparkov none | weight | under | SMOTE | ADASYN |
|---|---|---|---|---|---|---|---|---|---|---|
| LR | .701 | .718 (+.017) | .762 (+.061) | .753 (+.052) | .715 (+.014) | .593 | .406 (−.188) | .489 (−.105) | .492 (−.101) | .434 (−.160) |
| RF | .775 | .776 (+.000) | .754 (−.022) | .774 (−.001) | .776 (+.001) | .951 | .957 (+.007) | .943 (−.008) | .962 (+.011) | .963 (+.012) |
| XGBoost | .796 | .785 (−.010) | .769 (−.027) | .780 (−.016) | .770 (−.026) | .970 | .977 (+.007) | .963 (−.006) | .975 (+.005) | .975 (+.005) |
| MLP | .767 | .745 (−.022) | .758 (−.009) | .710 (−.057) | .712 (−.055) | .965 | .946 (−.019) | .917 (−.048) | .953 (−.012) | .954 (−.011) |

Sparkov test PR-AUC (none → best): XGBoost .968 → .978 (weight), RF .950 → .963 (ADASYN), MLP .964 (none best), LR .529 (none best).

Findings:
- On the ranking metric (PR-AUC), imbalance handling brings no large gain:
  - ULB: for trees, every change is within the CV std (.04–.06), with no consistent sign.
  - Sparkov: RF and XGBoost gain a little but consistently (+.005 to +.012, better in 5/5 folds) with class weight, SMOTE and ADASYN. Undersampling costs them a little.
  - MLP gets worse beyond the CV std: ULB SMOTE/ADASYN −.057/−.055 (std .051); Sparkov all four methods are worse in 5/5 folds (weight −.019, under −.048; std .014).
- Undersampling is the worst method for RF and XGBoost on both datasets and for MLP on Sparkov. It discards most legit rows (about 98% on ULB, 94% on Sparkov). Exception: on ULB it is MLP's best method (.758).
- LR flips sign between the datasets:
  - ULB: resampling helps a little;
  - Sparkov: it hurts a lot. LR is misspecified on Sparkov (see step-6 diagnostics). A plausible, not yet verified, explanation: reweighting pulls its single linear boundary toward the frauds, so many legit high-amount or night transactions are ranked above frauds.
- MLP degrades with SMOTE/ADASYN on ULB (synthetic points in the 28-dim PCA space).
- Rebalancing mainly shifts and recalibrates the scores. With the threshold re-chosen on OOF scores, test F1 of the tree models changes by at most .034. MLP and LR change more (ULB MLP under −.090, ULB LR ADASYN +.070, Sparkov LR weight −.128).
- Conclusion for the report: keep the natural ratio and handle imbalance through the metric (PR-AUC) and the threshold (7b). The only small, consistent (5/5 folds) gains are tree ensembles on Sparkov with class weight, SMOTE or ADASYN (RF +.007 to +.012, XGBoost +.005 to +.007 CV PR-AUC).

**7b Threshold rules** (from saved step-6 scores; all rules fixed on OOF scores):
- Cost model: a missed fraud costs its amount; each alert costs C_a = 5 (sensitivity analysis with 1 and 25).
- Savings = 1 − cost / (total fraud amount).
- Totals: ULB test 97 frauds, 11,596 total fraud amount; Sparkov test 2,145 frauds, 1,133,325.

| Dataset / model | max-F1 (step 6): F1 / savings | cost-min global: F1 / savings | amount-aware: F1 / savings | oracle savings (test, reference) |
|---|---|---|---|---|
| Sparkov XGBoost | .922 / .948 | .712 / .975 | .758 / .979 | .975 |
| Sparkov RF | .904 / .941 | .713 / .976 | .617 / .973 | .977 |
| Sparkov MLP | .918 / .930 | .619 / .974 | .706 / .978 | .976 |
| ULB XGBoost | .782 / .712 | .782 / .712 | .372 / .774 | .767 |
| ULB MLP | .805 / .753 | .488 / .724 | .248 / .839 | .753 |
| ULB Isolation Forest | .000 / −.037 | .115 / .250 | n/a | .321 |

- On Sparkov the cost rule halves the total cost (XGBoost 59,268 → 28,447; savings .948 → .975) and cuts the missed-fraud amount by about 80% (48,708 → 9,702). It does so by raising about 2× as many alerts (0.38% → 0.67%) at lower precision, which is why its F1 drops. F1 and money are different objectives.
- The amount-aware rule (alert if score × amount ≥ t) gives the highest savings on most models, sometimes above the single-threshold oracle (ULB MLP .839 vs .753).
- ULB Isolation Forest: the max-F1 threshold fails on test (0 TP, worse than doing nothing). The cost rule recovers savings of .25, which is still below the test oracle (.321), and F1 stays low (.115). Choosing the threshold for the right objective mitigates the threshold-transfer problem but does not make Isolation Forest a good detector.
- Threshold stability: the per-fold max-F1 thresholds are tight on Sparkov (XGBoost .19–.38) but unstable on ULB (XGBoost .07–.96, only 31–84 frauds per fold). The median-of-folds rule gives almost the same test result as the pooled rule. Exact F1 ties pick the lower threshold (`best_f1_threshold`). This matters once: ULB AdaBoost fold 3 has two thresholds with F1 = .800 (.458 and .523), and the higher one would move its f1_fold_median test F1 from .730 to .779.
- Alert budget: the OOF 99.5th-percentile score, applied to test. Realised test alert rates:
  - Sparkov: 0.34–0.59%;
  - ULB: 0.15–1.64%.

  A fixed score threshold therefore does not fix the alert volume when the period changes (drift). Naive Bayes saturates at probability 1.0 and overshoots.
- Cost sensitivity: as C_a rises from 1 to 25, the optimal number of alerts falls and savings drop (Sparkov XGBoost .991 → .927). For the top Sparkov models, the OOF-chosen threshold stays within .001–.002 of the test oracle (XGBoost, RF, MLP). Weaker models fall further behind: DT at C_a = 25 by .010, Isolation Forest by .028, Autoencoder by .042. On ULB the gap is larger (XGBoost C_a = 25: .429 vs oracle .592), because too few frauds give a noisy cost curve.

**7c Shuffled vs time-ordered CV** (Sparkov, labelled bonus; `results/cv_shuffle/sparkov/`). CV PR-AUC, with "minus locked test" in brackets:

| Model | TSS mean ± std | TSS last fold (5/6) | Shuffled SKFold ± std | Shuffled, grouped by card ± std | Test |
|---|---|---|---|---|---|
| LR | .593 ± .042 (+.064) | .617 (+.087) | .604 ± .017 (+.075) | .606 ± .011 (+.076) | .529 |
| RF | .951 ± .019 (+.001) | .968 (+.018) | .965 ± .003 (+.015) | .962 ± .006 (+.013) | .950 |
| XGBoost | .970 ± .012 (+.001) | .980 (+.012) | .985 ± .002 (+.016) | .980 ± .005 (+.011) | .968 |
| MLP | .965 ± .014 (+.001) | .979 (+.015) | .976 ± .004 (+.012) | .975 ± .006 (+.011) | .964 |

- Accuracy of the estimate: for trees and MLP, the shuffled CV overstates the test score by .012–.016, while the TSS mean is within .001 of test.
- Overconfidence: the shuffled CV understates the uncertainty about 5×, with std .002–.004 vs .012–.019 for TSS. Its folds all come from the same period, so they agree with each other but not with the future.
- Size of the bias: honest, but small on Sparkov (≈ 1.5 points).
  - The TSS last fold, at a similar training size, is just as high (+.012–.018 vs test). So most of the shuffled-vs-TSS-mean gap is training size plus period difficulty: test prevalence is .386% vs a train prevalence of .579%, and PR-AUC falls with prevalence.
  - Same-card leakage is small: grouping by card lowers the shuffled CV of RF, XGBoost and MLP by only .001–.005 (LR: +.002) (in the shuffled folds every validation card also appears in training; in the grouped folds none does).
  - Plausible reasons for the small effect: the history features use past rows only, and this simulated data has little drift.
- LR is the exception: every CV overstates its test score by .06–.09. The linear model is the most sensitive to the train→test shift.

**7d Learning curves** (`results/learning_curves/`):
- ULB: RF, XGBoost and MLP rise with training size, and LR is flat (its train PR-AUC falls toward validation: high bias).
- At 50% the "recent" subset beats "random" for all four models (LR .748 vs .668, RF .715 vs .703, XGBoost .769 vs .740, MLP .750 vs .732). That hints at drift, but it is weak evidence:
  - the ULB validation fold has only 33 frauds;
  - the recent subsets' fraud counts are not controlled: the most recent 5% has only 3 frauds (skipped), and the most recent 10% has 5, where MLP collapses to .155.
- Sparkov (validation = last fold, 0.57% fraud; pool 1.08M rows). Random-subset validation PR-AUC at 5% → 100% of the pool:
  - XGBoost .929 → .980;
  - RF .911 → .968;
  - MLP .857 → .979;
  - LR .602 → .617 (flat, high bias: its train PR-AUC ≈ validation ≈ .60).

  Trees, XGBoost and MLP are still rising at 100%, so more data would still help. Trees have train PR-AUC 1.0, but validation keeps improving, so this is not harmful overfitting. For MLP the train–validation gap shrinks from .943 / .857 to .983 / .979.
- Recency vs size: at equal size, "most recent" and "random" rows differ by ≤ .02 (XGBoost: random is better at small sizes; MLP and LR: recent is slightly better). Fraud counts are similar from 25% up (1,570 vs 1,532). Below that, the recent subsets have about 20% more frauds (5%: 370 vs 314; 10%: 758 vs 628). On Sparkov, data size matters far more than recency (little drift). This supports reading the fold-5 > fold-1 trend in step 6 as largely a data-size effect (the step-6 validation folds also differ in prevalence, so it is not a clean proof).

## Step 8 results (final model, explanations, ablation)

Code: `src/final_model.py` (8a), `src/ablation.py` (8b); skill `run-experiments --experiment final_model|ablation`. Outputs: `results/final_model/{ulb,sparkov}/`, `results/ablation/sparkov/`.

**8a Final model** = XGBoost, natural ratio, `cost_global` threshold at C_a = 5 (OOF). The refit reproduces the saved step-6 test scores exactly (max |diff| = 0 on both datasets).

| Dataset | threshold | alerts (rate) | TP / FP / FN | precision | recall | F1 | savings (max-F1 rule) |
|---|---|---|---|---|---|---|---|
| Sparkov | .0031 | 3,749 (0.67%) | 2098 / 1651 / 47 | .560 | .978 | .712 | .975 (.948) |
| ULB | .2305 | 77 (0.10%) | 68 / 9 / 29 | .883 | .701 | .782 | .712 (.712; same alerts) |

Cost sensitivity, C_a ∈ {1, 5, 20, 50} (thresholds re-fixed on OOF for each C_a; XGBoost, RF, MLP, LR from saved scores; `results/final_model/<ds>/cost_sensitivity.csv`):
- Sparkov: **stable**. For every C_a, cost_global beats the max-F1 rule in savings for 4/4 models (XGBoost .991/.975/.938/.869 vs .955/.948/.920/.864), and stays within .000–.004 of the test oracle. The amount-aware rule is ≥ cost_global for 3/4 models at C_a 1–20 and 4/4 at 50. Model ranking: RF ≈ XGBoost > MLP > LR at every C_a. As C_a rises the optimal alert count falls (XGBoost 5,882 → 2,253 alerts) and the cost rule converges to the max-F1 rule (C_a = 50: F1 .911 vs .922).
- ULB: **not stable**.
  - cost_global ≥ max-F1 for 3/4 models at C_a 1 and 5 (at C_a 5, XGBoost is a tie: both rules give the same 77 alerts), but only 1/4 at C_a 20 and 50. XGBoost at C_a 50: .294 vs max-F1 .413; the best single score threshold on test is .422.
  - The amount-aware rule is the most robust there: ≥ cost_global for 4/4 at C_a 50; XGBoost .610.
  - `oracle` bounds score-threshold rules only, so the amount-aware rule can exceed it.
  - Likely cause (hypothesis): only 273 OOF frauds, so the OOF cost curve is noisy.
- Drift of the cost-optimal threshold (`cost_threshold_drift.csv`), XGBoost, C_a = 5: Sparkov per-fold optimum .0025–.0102, pooled OOF .0031 (used), test optimum .0119 (the cost curve is flat there, so savings still match the oracle: .975 vs .975). ULB per-fold optimum .0015–.97, test optimum .0056 (used .2305). The best threshold moves between periods, the evidence for the recommendation below.

Feature importance (Sparkov, final XGBoost):
- Exact TreeSHAP, in log-odds. Groups: the `category` one-hot columns are summed, and so are hour / hour_sin / hour_cos (one time-of-day group).
- Top by mean |SHAP| on random test rows: log_amt 2.15, amt_sum_24h 1.26, hour 1.14, category 1.01, amt_to_card_mean .69, log_secs_since_prev .47, n_txn_24h .46.
- Permutation (drop in test PR-AUC from .968 when the group is shuffled): log_amt .907, category .540, amt_sum_24h .220, hour .194, age .046, n_txn_24h .033; every other group < .03.
- The 8 history features hold 40% of mean |SHAP| (36% on frauds, 39% of gain). `is_first_txn` is unused (≈ 0).
- Beeswarm: high amount, high past-24h spend, night hours (in the plot the `hour` group is coloured by raw hour, so night shows as both high, 22–23, and low, 0–3, values) and amount ≫ the card's past mean push toward fraud. Many transactions in the past 24h / 7 days push toward legit: many small purchases are normal, while fraud shows few but large amounts.
- ULB: V14 dominates for frauds (mean |SHAP| on frauds 5.96, permutation drop .470, 77% of gain). By permutation drop, the next are V7 .245, V4 .055, V12 .024. On random rows (mostly legit), V4 has the largest mean |SHAP| (1.39 vs V14 .77). The PCA features are not interpretable, so the report discusses ULB importance only briefly.

Case studies (`case_studies.csv`, `large_fn.csv`, `cell_profile.csv`, `fn_vs_tp_shap.csv`), Sparkov:
- TP: the typical fraud is a large amount (median 404, 5.5× the card's past mean) at night (85% between 22h and 04h), in shopping_net / grocery_pos / misc_net, after heavy spending in the past 24 h (median past-24h spend 1,834).
- FP (1,651): mostly small night-time transactions after above-normal spending (median amount 25.7; 63% at night; median past-24h spend 515 vs 206 for a random 20k TN sample and 1,834 for TP; `cell_profile.csv`), i.e. legit purchases that partly look like the burst pattern. Not all are small: 25% of FP amounts are > 500. At C_a = 5 each costs only 5; the cost rule accepts them on purpose.
- FN (47): mostly small (median 47.6, 0.78× card mean; but 21% are > 500), in daytime (only 43% at night) and in low-fraud categories (travel, personal_care, kids_pets). 34% are the card's first fraud vs 9% of TP: no burst yet, so the velocity features give no signal.
- **The 10 largest-amount FN** (586–1,054, about 9–16× the card's past mean, range 8.9–16.4; scores .0002–.0022 vs threshold .0031):
  - `amt_sum_24h` is among the top-3 pushes toward legit for 8/10.
  - Category is among the top-3 pushes toward legit for 7/10 (misc_net 5/10).
  - Two different patterns:
    1. **The 5 largest** (776–1,054) are single large purchases on a quiet card: past-24h spend 0–133, and `amt_sum_24h` is their strongest push toward legit (SHAP −2.8 to −3.4). 4 of the 5 are the card's first fraud, and 3 are in daytime (07–12h). This is unlike the typical night-time burst.
    2. **The other 5** (586–630) are at night, mostly after heavy spending (past-24h spend 170–1,809; 4 of them on cards with earlier frauds). For all 5, category (misc_net / misc_pos / shopping_pos) is among the top-3 pushes toward legit; for 2 of them, n_txn_24h (7 and 2 transactions in the past 24 h) is too.
  - The amount-aware rule would catch 4/10.
- ULB: amount does not explain the misses (median amount FN 7.59 vs TP 2.95; share > 500: .069 vs .088). The FN lack the PCA fraud signal: FN − TP mean SHAP is V14 −6.27, V7 −2.57, V12 −1.25 (mean SHAP of V14: FN 1.44, TP 7.71). The largest FN (1,097) has V14 = +.99 (normal), so the PCA features carry no fraud signal for it.

**8b Ablation (Sparkov, the 8 per-card history features removed)**: same protocol as step 6. `results/ablation/sparkov/summary.md`, `ablation.png`.

| Model | CV all → no history | test all → no history (drop) | test F1 all / no hist. | folds worse |
|---|---|---|---|---|
| XGBoost | .970 → .899 | .968 → .874 (−.094) | .922 / .818 | 5/5 |
| RF | .951 → .893 | .950 → .874 (−.076) | .904 / .843 | 5/5 |
| MLP | .965 → .899 | .964 → .889 (−.076) | .918 / .842 | 5/5 |
| LR | .593 → .427 | .529 → .376 (−.153) | .609 / .455 | 5/5 |

- The history features are worth 7–9 PR-AUC points for the strong models (−.058 to −.071 CV, consistent in 5/5 folds) and 15 points for LR. This is consistent with the SHAP reading (≈ 40% of attribution); the ablation measures the marginal value after re-training, so the two numbers are not directly comparable.
- Without them, Sparkov is still easy: .87–.89 test PR-AUC from amount, hour, category and demographics alone, above every ULB model (best test PR-AUC .80: MLP .798, RF .794). So both explanations hold: the simulated fraud pattern is simple, and the history features add a large, consistent gain on top.
- Without history, the three strong models are equal in CV (.893–.899; test .874–.889, with MLP .015 above the other two), so the XGBoost lead in step 6 comes partly from exploiting the history features best.
- Run note: the ablation RF/MLP ran at the same time as the Sparkov final_model job. That affects speed only; the fits are seeded and deterministic, and nothing ran out of memory.

## Step 9 results: stacking (`src/stacking.py`, `results/stacking/`)

Protocol (fixed before looking at test): level-1 = the step-6 OOF scores (no base model re-trained); transform = logit for probabilities, log for the AE reconstruction error; meta-learner = StandardScaler + LR (natural ratio), C ∈ {0.01, 0.1, 1, 10} chosen by a time-ordered CV on the OOF rows (train folds 1..k, validate fold k+1, folds 2..5); threshold = cost_global at C_a = 5 on the pooled meta-OOF scores; refit on all OOF rows → test scores of the refit base models. Main stack (user request, diverse families) = XGBoost + MLP + Autoencoder; also xgb+mlp, all 11, and a no-fit mean of z-scores. Reference = XGBoost (best single model by CV on both datasets). Same folds as step 6, so the per-fold prevalence (PR-AUC no-skill baseline) is the step-6 one. Test difference: paired bootstrap 95% CI, 500 resamples; on Sparkov a **cluster bootstrap over cards** (a card's frauds come in bursts, rows are not independent), on ULB a row bootstrap (no card id).

| | Sparkov meta-CV | Sparkov test | ULB meta-CV | ULB test |
|---|---|---|---|---|
| XGBoost (reference) | .974 | .968 | .790 | .778 |
| MLP | .971 | .964 | .759 | .798 |
| **xgb+mlp+ae (main)** | **.981** (4/4 folds > XGB) | **.976** (+.008, CI [.005, .010]) | .795 (2/4 folds) | .797 (+.019, CI [.008, .032]) |
| xgb+mlp | .981 (4/4) | .976 | .792 (3/4) | .788 |
| all 11 | .981 (4/4) | .976 | .797 (3/4) | .800 |
| mean z, no fit | .955 (0/4) | .943 | .796 (2/4) | .803 |

At the cost threshold (C_a = 5), test:
- Sparkov: main stack 3,265 alerts, TP 2105 / FP 1160 / FN 40, F1 .778, MCC .795, savings .981 vs XGBoost 2097 / 1600 / 48, F1 .718, savings .975: about **440 fewer false alarms (−28%) with 8 more frauds caught**.
- ULB: main stack 69 / 6 / 28, F1 .802, savings .730 vs XGBoost 68 / 9 / 29, .782, .712.
- Note: the XGBoost row here uses a threshold fitted on OOF folds 2..5 (same rows as the stacks), so it has 3,697 alerts instead of the 3,749 of the step-8 final model (threshold on folds 1..5); test PR-AUC is identical.

Findings:
- **Sparkov: stacking helps, a little but consistently**: better in all 4 meta-CV folds and on test (card-level CI excludes 0). The gain comes from combining XGBoost and MLP (meta coefficients ≈ 1.3 and 1.4 on standardised logits); the **autoencoder gets weight ≈ 0** and xgb+mlp is as good as the main stack. Adding all 11 models does not help further. A plain average of z-scores is worse than XGBoost alone (the weak AE gets equal weight), so the meta-learner's weighting matters.
- **ULB: not shown to be better.** In meta-CV the main stack beats XGBoost in only 2/4 folds (+.005 mean); the test gain (+.019) puts it at the level of the MLP alone (.798), and the bootstrap CI only covers test-sample noise (97 test frauds), not the instability across time folds. Here the AE gets a non-zero weight (+.44), unlike Sparkov, but the C grid is flat (.7947–.7948) and the inputs are correlated, so individual coefficients are not stable. The stacks are also unstable at the cost threshold: xgb+mlp saves only .608 vs .712 for XGBoost.
- Answer to the step-9 question: on Sparkov, yes, but small (+.008 PR-AUC; −28% false alarms with slightly higher recall, +8 frauds caught), at the cost of running and monitoring two models; on ULB, no reliable gain. The final model stays **XGBoost** (fixed in step 8); the stack is reported as an optional upgrade for Sparkov-like data. Caveats: (1) the meta-learner is trained on OOF scores from base models fit on fewer rows than the refit models that produce the test scores; likewise the threshold comes from meta-OOF scores pooled from 4 meta-models (folds 1, 1-2, 1-3, 1-4) and is applied to the meta-model refit on folds 1-5. (2) meta-CV PR-AUC is a model-selection score, not an unbiased estimate: C was chosen on the same folds, and so were the base models' hyper-parameters in step 6. (3) Single-model rows use the raw scores (the logit clipping only feeds the meta-learner), so they match step 6. (4) Order of work: the stack list, C grid, main stack and threshold rule were in the code before any test number was seen; after the first ULB run only the summary formatting changed, and after code review the bootstrap became a card-level cluster bootstrap (Sparkov) and single-model rows switched to raw scores; nothing was re-chosen.

## Report notes (user requests, 2026-12-14)

- SVM on ULB: report the test PR-AUC as the mean over 10 training subsamples, 0.757 ± 0.008, and state that 0.781 is a single run (refit seed 142). Source: `results/baselines/diagnostics_step6.json`.
- Recommendation (user request): thresholds are not stable over time (8a drift table; 7b alert-budget drift), so in production **re-calibrate the threshold periodically** on recent labelled data (e.g. monthly, or when the alert rate drifts from its target), and re-check the C_a assumption with the review team.
- ULB threshold rule (user decision, 2026-12-14): the final model on ULB **keeps cost_global** (C_a = 5, chosen on OOF). Do NOT switch to the amount-aware rule because it looked more robust on test in the 8a sensitivity table; in the report that is a **post-hoc observation and a future direction** (e.g. validate an amount-aware rule on a longer, out-of-time period before adopting it).
- Limitations / future work (user request): on Sparkov, 34% of the final model's FN are the card's **first** fraud (vs 9% of TP). The per-card history features only start to fire once a fraud burst is under way, so first-fraud detection is a limitation; future direction: features that do not need earlier fraud on the card (e.g. merchant- or device-level signals, population-level drift of the card's behaviour), or a separate model for the first transaction of an unusual pattern.
- Put the LR splines / interaction table (fold 5: plain 0.618 → splines 0.846 → + category × numeric 0.945, XGBoost 0.980) in the Discussion, as evidence that LR's low Sparkov score is underfitting of a non-linear fraud pattern.

## Step 10: PaySim (done, 2026-12-15)

Design decisions (2026-12-15; EDA `results/eda/paysim/`):
- Data: Kaggle `ealaxi/paysim1`, 6,362,620 rows, 8,213 frauds (0.129%), `step` 1–743 = hours of a 30-day simulation. Download verified (rows, frauds).
- **Modelling set = TRANSFER + CASH_OUT only** (2,770,409 rows, 0.297% fraud): the other three types have no fraud, also in the train period. Reported as a fixed rule: other types are never alerted.
- **Split**: time order, cut after step 354 = where the modelling rows reach 80% (whole steps). Train steps 1–354: 2,217,905 rows, 3,955 frauds (0.178%); test steps 355–743: 552,504 rows, 4,258 frauds (0.771%). Why not 80% of the time range (as ULB): legit volume collapses after ~step 400 while frauds per step stay flat (~10/step), so that cut would leave 51k test rows at 3.2% fraud. The prevalence shift (0.18% → 0.77%) remains and must be reported; test PR-AUC is not comparable to CV PR-AUC (different no-skill baselines).
- **Balance columns are not features**: the dataset note says detected frauds are cancelled and the four balance columns must not be used. They nearly reveal the label (origin balance adds up for 99.5% of frauds vs 9.5% of legit; amount = full origin balance for 97.8% of frauds vs 0.0%). Kept only as `demo_*` columns for an ablation that adds them back ("how much would they inflate the score").
- `isFlaggedFraud` (16 rows, a simulator rule) dropped. `nameOrig` almost never repeats (9,298 of 6.35M), so no origin history.
- **Features (12)**: log_amount, is_transfer, hour (+ sin/cos; hour = step mod 24), and 7 destination-account history features from strictly earlier steps of the same `nameDest`, over all five transaction types (same-step rows are not "past"): dest_is_new, log_dest_n_past, dest_n_24h, log_dest_amt_sum_24h, log_dest_mean_amt_past, log_amt_to_dest_mean, log_steps_since_dest_prev. Leakage check (`check_paysim_leakage.py`, output in `results/preprocess/paysim_leakage_check.txt`) ALL PASS (feature list disjoint from demo_*/ids/label; brute force 900 rows; future perturbation max diff 0; processed files incl. demo_* match); a deliberate leak (window including the current step) is caught.
- EDA facts for the report: legit transactions happen almost only in daytime, so the fraud rate is 64% at hour 5 (train period); TRANSFER/CASH_OUT destinations seen in an earlier step: legit 84.9%, fraud 36.7%.
- Same protocol as ULB/Sparkov (TimeSeriesSplit(5), val frauds per fold 1336/474/591/570/512, grid, caps as Sparkov: KNN 200k, SVM 50k, AdaBoost 300k, AE 300k). Note: the inner TimeSeriesSplit cuts on row counts, so a fold boundary can fall inside one step (an hour holds up to ~20k rows); features are unaffected (strictly earlier steps), but a fraud TRANSFER and its CASH_OUT in the same step can land on both sides. The outer train/test cut is on a whole step.
- **Review cost C_a for PaySim = 18,000** (code review finding, fixed before any PaySim threshold result): C_a = 5 suits card amounts, but PaySim amounts are ~3,600× larger (median legit train amount 172,162 vs Sparkov 47.3), so C_a = 5 would make almost every alert worthwhile. PaySim keeps Sparkov's ratio C_a / median legit train amount (10.6%): every C_a (main 5 and the grids 1/5/20/50, 1/5/25) is multiplied by 3,600 (`thresholds.COST_SCALE`). ULB and Sparkov are unchanged (scale 1; threshold results re-run bit-identical).
- Disclosure for the report: the split rule (80% of rows, not 80% of time) was chosen after looking at the volume and fraud rate over the whole month, test period included; the rule itself uses only row counts, no labels.
- **Baselines (step-6 protocol, `results/baselines/paysim/`)**, CV PR-AUC mean ± std → test PR-AUC (test no-skill = .0077; CV fold no-skill .0013–.0036, so CV and test PR-AUC are not comparable):

| Model | CV | Test | | Model | CV | Test |
|---|---|---|---|---|---|---|
| **XGBoost** (depth 4) | **.388 ± .030** | .414 | | AdaBoost | .265 ± .096 | **.458** |
| MLP | .365 ± .111 | .442 | | SVM (50k) | .264 ± .084 | .347 |
| RF | .309 ± .153 | .297 | | KNN (200k) | .166 ± .084 | .301 |
| Decision Tree | .251 ± .130 | .258 | | LR | .140 ± .051 | .324 |
| Isolation Forest | .076 ± .021 | .256 | | NB | .028 ± .015 | .127 |
| Autoencoder | .028 ± .017 | .017 | | | | |

  - PaySim without the balance columns is **hard**: best CV .39 (XGBoost, also the most stable), vs .97 on Sparkov and .80 on ULB. XGBoost is again the best model by CV, so it is the final model (same rule as ULB/Sparkov).
  - **Fold 4 collapse (temporal drift case)**: in CV fold 4 (steps 254–306) most models drop to PR-AUC .03–.17 (RF .037, DT .032, KNN .037), XGBoost keeps .348. Cause: in steps 304–305 (16–17h) there is a burst of legitimate TRANSFERs with very large amounts (median 4.28M vs 406k in the other fold-4 steps and 482k over the whole train period, ~3.5k legit TRANSFERs per step; numbers in `results/diagnostics/paysim/diagnostics.md`, `src/diagnostics_paysim.py`); fraud is large-amount, so these legit rows take the top scores (RF: 1,727 of its 2,000 highest-scored fold-4 rows are FP from steps 304–305).
  - Unsupervised detectors fail (AE .03 CV; IF .08), as on the other datasets: fraud here is not "unusual" in the feature space without balances.
- **Thresholds (`results/thresholds/paysim/`, C_a = 18,000)**, XGBoost test: max-F1 (pooled OOF) F1 .418, savings .685; **cost_global** threshold .033 → 8,262 alerts (1.5%), TP 2605 / FP 5657 / FN 1653, recall .612, F1 .416, savings **.852**; amount-aware .896; oracle .918. As on ULB/Sparkov the cost rule beats max-F1 on savings; amount-aware is better again (post-hoc observation, as for ULB). Per-fold cost-optimal thresholds drift a lot (.021–.121 at C_a 18,000; test-optimal .009, i.e. lower than OOF, consistent with the higher test prevalence).
- **Final model (`results/final_model/paysim/`)**: XGBoost depth 4, natural ratio, cost_global; refit = saved step-6 scores (max diff 0). Test PR-AUC .414, ROC-AUC .942, MCC .433. C_a sensitivity (3,600 / 18,000 / 72,000 / 180,000): cost_global ≥ max-F1 savings for 4/4 checked models at the first three, 3/4 at 180,000; XGBoost has the best cost_global savings except at 180,000 (RF).
  - Importance: top SHAP on frauds = `hour` (2.74), `log_steps_since_dest_prev`, `log_amount`, `log_dest_amt_sum_24h`, `is_transfer`; permutation drop largest for `log_amount` (.34), `hour` (.26), `is_transfer` (.23). The 7 destination-history features hold 52% of mean |SHAP| on random test rows, 45% on frauds, 44% of gain.
  - Cell profile: TP are large (median 945k, 48% ≥ 1M) and at night (53% in hours 0–7); **FN are smaller than TP (close to typical legit amounts) and daytime** (median 243k vs TP 945k, FP 175k, TN 168k; 12% ≥ 1M; 5% at night) — the model learned "large + night", frauds that look like normal daytime transfers are missed. The 10 largest FN are all 10M TRANSFERs to new destinations in daytime. 99% of all cells have no earlier fraud to the same destination, so (unlike Sparkov's first-fraud-per-card) destination fraud history would not help.
- **Stacking (`results/stacking/paysim/`)**: no gain in model selection: meta-CV .374 (xgb+mlp+ae) / .382 (xgb+mlp) vs XGBoost .392 (2/4 and 3/4 folds better). Test +.013 (.427 vs .414, destination-cluster CI [.011, .014]) but at the cost threshold fewer TP (1967 vs 2292) and lower savings (.783 vs .817). (The XGBoost row here uses a cost threshold fitted on OOF folds 2–5 like the stacks, so it differs from the step-8 final model: 5,942 vs 8,262 alerts, savings .817 vs .852.) AE weight ≈ 0 (−.07). Conclusion as before: final model stays XGBoost. `results/stacking/stacking.png` now has 3 panels.
- **Ablations (`results/ablation/paysim/`)**, change = variant − all features:
  - `no_history` (drop the 7 destination features): CV lower in 5/5 folds for all 4 models (XGBoost −.084, RF −.079, MLP −.081, LR −.089). Test is mixed (XGBoost +.003, RF +.085, MLP −.024, LR −.164): CV (5 periods) is the decision basis, test is one shifted period.
  - `with_balances` (add the forbidden balance columns): PR-AUC jumps for every model: CV XGBoost .997, RF .998, MLP .905, LR .815; test XGBoost 1.000, RF 1.000, MLP .959, LR .916. This quantifies the leak: with them the task is trivial, which is why they are excluded.
- **Imbalance (`results/imbalance/paysim/`)**: by CV, every method is worse than the natural ratio for all 4 models (XGBoost: weight −.022, under −.036, SMOTE −.049, ADASYN −.037; per fold mostly lower, e.g. SMOTE is higher only in folds 1–3). **On test** most methods help: XGBoost +.10 to +.11 with all four methods (class weight .528), MLP +.10/+.12 with weight/undersampling (SMOTE/ADASYN −.01), RF +.09 with undersampling; LR is worse with all. Methods were chosen on CV a priori, so the natural ratio stays (no switch after seeing test); report as a CV-vs-test disagreement.
  - **Not a prevalence effect** (QA finding, `results/diagnostics/paysim/imbalance_reweighted.csv`): re-weighting test frauds to the train prevalence (0.178%) leaves the gap (XGBoost .199 → weight .351; MLP .245 → under .406), and it shows in both test halves. Changing the prior alone would not change the ranking, so the gain comes from a different learned ranking. Hypothesis (not verified): the test period's distribution changes (legit volume collapses after ~step 400, composition changes) favour models that weight frauds more.
- **Learning curves (`results/learning_curves/paysim/`)**: `recent` (newest rows before validation) beats `random` from 10% upward for all 4 models, and the 25–50% most recent rows beat all the data (XGBoost recent 25% .483 vs 100% .428; MLP 50% .490 vs .417). Old data hurts → temporal drift; training on a recent window is a future direction (not used, chosen post hoc). 5% recent fails (only 54 frauds). Caveat: one validation fold and one `recent` run per fraction.

## Next step

Submit the 4-page report (`report/report_short_en.pdf` or `.docx`, saved locally as `report/project.pdf` / `report/project.docx`, with page numbers; AI statement, a short case study, algorithm rationale and final XGBoost settings moved into the 4-page body on 2026-12-16) on Brightspace by 2026-12-19 23:59 (US time). AI usage statement and name confirmed by the author (2026-12-16).
