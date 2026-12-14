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
| 6 | Baselines: 11 algorithms with TimeSeriesSplit CV + test: `src/baselines.py`, skill `run-experiments` (was `run-baselines`) → `results/baselines/` | ✅ Done (2026-12-14) |
| 7 | Advanced: imbalance methods, threshold/cost, shuffled-vs-time CV experiment, learning curves: `src/imbalance.py`, `src/thresholds.py`, `src/cv_shuffle.py`, `src/learning_curves.py` | ✅ Done (2026-12-14) |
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

## Report notes (user requests, 2026-12-14)

- SVM on ULB: report the test PR-AUC as the mean over 10 training subsamples, 0.757 ± 0.008, and state that 0.781 is a single run (refit seed 142). Source: `results/baselines/diagnostics_step6.json`.
- Put the LR splines / interaction table (fold 5: plain 0.618 → splines 0.846 → + category × numeric 0.945, XGBoost 0.980) in the Discussion, as evidence that LR's low Sparkov score is underfitting of a non-linear fraud pattern.

## Next step

Step 8 (planned, user request 2026-12-14): case studies (TP/TN/FP/FN) + SHAP, PLUS a feature-group ablation on Sparkov: re-run the top models (XGBoost, RF, MLP, LR) with the 8 per-card history features removed (`is_first_txn` … `amt_to_card_mean`), same protocol, and report the PR-AUC drop. SHAP alone cannot prove the history features cause the high Sparkov scores (Sparkov is simulated, its fraud pattern may be simple from amount/hour/category alone).
