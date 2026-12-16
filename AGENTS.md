# AGENTS.md

Instructions for any AI coding agent (Claude, Codex, Cursor, Copilot, …) working in this repository. Read this file and `Progress.md` before doing anything.

## 1. Project

**Course**: ECE 50836 Introduction to Data Mining (Purdue, Fall 2026), final project, individual.
**Topic**: Credit card fraud detection: a comparison of data mining algorithms on imbalanced, time-ordered transaction data.
**Deliverable**: a 2–4 page report, submitted as `Final_project.pdf` or `Final_project.docx`, due **2026-12-19 23:59** on Brightspace.

The report must contain: Introduction, Formulation (task, input, output), Datasets (source, statistics, preprocessing), Algorithm, Experiments (metrics + case studies), and the **AI usage disclosure statement** (copy the question from the assignment verbatim and answer it). It must read like an engineering paper: describe the data and **exactly how every model was evaluated** (split, CV, hyperparameter search space, chosen parameters, threshold rule, metrics). Raw data and computation logs are not needed in the report.

Both bonus parts are in scope:
- **Comparison**: at least 5 algorithms (plan: 11) on 2 datasets (3 if time allows), explaining on which data each algorithm works well or not.
- **Advanced analytics**: handle the data's challenges (class imbalance, temporal drift, feature engineering) and show the improvement.

## 2. Datasets

| Dataset | Source | Notes |
|---|---|---|
| ULB Credit Card Fraud (2013) | Kaggle `mlg-ulb/creditcardfraud` (the OpenML copy, id 1597, lacks `Time`, so do not use it) | 284,807 rows, 492 fraud (0.172%). Features `Time`, `Amount`, `V1`–`V28` (PCA-anonymized), label `Class`. Covers 2 days. |
| Sparkov (simulated) | Kaggle `kartik2112/fraud-detection` | `fraudTrain.csv` (2019-01 → 2020-06) + `fraudTest.csv` (2020-06 → 2020-12), ~1.85M rows, ~0.5% fraud, readable features. Label `is_fraud`. |
| PaySim (optional, 3rd) | Kaggle `ealaxi/paysim1` | Only if time allows. |

Data lives in `data/` (git-ignored). Download scripts must be re-runnable.

**Kaggle credentials**: `KAGGLE_API_TOKEN` in `.env` at the repo root. Load it with `python-dotenv` **before** `import kaggle` (kaggle authenticates on import). Never open, print, log or commit `.env`.

## 3. Algorithms

- Supervised (9): Logistic Regression, Naive Bayes, KNN, Decision Tree, SVM (on a subsample, it does not scale), Random Forest, AdaBoost, XGBoost, MLP.
- Unsupervised anomaly detection (2): Isolation Forest, Autoencoder (sklearn `MLPRegressor` trained on normal transactions only; reconstruction error = anomaly score).
- Last experiment: Stacking. Question to answer: does it beat the best single model? "No, not worth the complexity" is an acceptable conclusion.

## 4. Evaluation protocol (non-negotiable rules)

1. **Time order first.** Outer split by time: ULB first 80% of time → train, last 20% → test; Sparkov uses its official train/test files. The test set is used **once**, after all choices are made.
2. **Inner CV = `TimeSeriesSplit`** (validation always after training). Never shuffle time-ordered data, except in the explicitly labeled bonus experiment "shuffled StratifiedKFold vs TimeSeriesSplit" on Sparkov, whose purpose is to quantify how much shuffling inflates the score.
3. Because TimeSeriesSplit cannot keep the fraud ratio equal across folds, do all of:
   - report fraud count and ratio of every fold;
   - ensure each validation fold has enough frauds (≈ ≥30); otherwise reduce n_splits (5 → 4 → 3);
   - handle imbalance only on the training side; validation/test keep their natural ratio;
   - report mean ± std across folds, and list per-fold scores (shows the more-data-is-better trend);
   - report PR-AUC next to its no-skill baseline (= fold prevalence).
4. CV is only for model selection. Final score = refit on the full training set → evaluate on the locked test set.
5. Resampling (SMOTE, ADASYN, undersampling) and scalers live **inside** an `imblearn.pipeline.Pipeline`, so they are fit only on training folds.
6. Decision threshold is chosen on validation (out-of-fold) predictions, never on test. Also report a cost-based threshold (missed fraud cost ≫ false alarm cost).
7. Overfitting: report train vs CV vs test scores per model; learning curves for key models.

**Metrics**: primary PR-AUC; also ROC-AUC, Precision, Recall, F1, MCC, confusion matrix, cost. Accuracy is reported only to show why it is misleading.

**Case studies**: show examples from all four confusion-matrix cells (TP, TN, FP, FN) and discuss them. Feature importance (built-in, permutation, SHAP), meaningful mostly on Sparkov.

## 5. Sparkov feature engineering: no future leakage

- **Time column = `trans_date_trans_time`, not `unix_time`.** EDA found `unix_time` is the timestamp shifted back by 2556 or 2557 days (the shift changes around the leap day), so within cards it steps backwards in time 559 times. Do not use `unix_time` for ordering or as a feature. Within a card, 44 transactions share the same second: treat same-timestamp rows as not-past for each other.
- Concatenate train + test files, sort by `cc_num`, `trans_date_trans_time`, compute features, then split back at the original boundary. Models are trained only on the train period.
- Cumulative/behavioural features (card's past average amount, number of transactions in past 24h, time since previous transaction, …) may only use **strictly earlier** transactions of the same card: `groupby().shift(1)`, time-based `rolling(..., closed="left")`. Handle ties (same timestamp) so they are not counted as "past".
- Processed files (`data/processed/*.parquet`) also carry `y` (label), `t` (time) and, for Sparkov, `cc_num`. Model code must select features from the explicit lists (`ULB features` in `results/preprocess/ulb_preprocess.json`, `SPARKOV_NUMERIC` + `SPARKOV_CATEGORICAL` in `src/preprocess.py`), never "all columns except y".
- **Never use `is_fraud` in any feature** (e.g. no "past fraud count").
- Keep an automated check: (a) recompute features for a random sample using only earlier rows and assert equality; (b) perturb future rows and assert past features are unchanged.

## 6. Environment and repo conventions

- Conda env: `data_mining_final_project` (Python 3.11). Run code with `conda run -n data_mining_final_project python <script>`. Dependencies in `requirements.txt`.
- Fix random seeds (`random_state=42`).
- Save every result table/figure under `results/` so report numbers can be traced to a file.
- Git: commit after every meaningful step with a clear message. `.env`, `background_info/`, `data/` are git-ignored and must never be committed. Remote: `https://github.com/YOYU001/Credit-Card-Fraud-Detection_Data-mining-Algorithm-comparison` (public repo, so double-check nothing secret is staged).
- Update `Progress.md` when a step is finished or a decision is made.
- Communicate with the user in Traditional Chinese (technical terms in English).

## 7. Claude Code subagents (`.claude/agents/`)

- `qa` (Opus): verifies results, reproducibility and leakage rules after each step.
- `code-review` (Opus): reviews code changes before commit.
- `research` (Sonnet): looks up dataset docs, algorithm background, references.
