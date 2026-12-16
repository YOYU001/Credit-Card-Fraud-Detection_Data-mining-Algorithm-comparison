# Credit Card Fraud Detection: Comparing 11 Data Mining Algorithms on 3 Datasets

Final project for **ECE 50836 Introduction to Data Mining** (Purdue University, Fall 2026).

📄 **Full report (PDF): [English](report/report_full_en.pdf) · [中文 (Traditional Chinese)](report/report_full_zh.pdf)**: every experiment, table and figure, with the complete evaluation protocol.

Fraud is rare (under 1% of transactions), so predicting "not fraud" for everything already gives over 99% accuracy while catching nothing. This project compares **11 algorithms** on **3 public datasets** with a **time-ordered, leakage-free evaluation protocol**. It also tests which techniques actually help with the three hard parts of fraud data: class imbalance, data that drifts over time, and limited feature information.

## Key results

| | ULB (real, PCA-anonymized) | Sparkov (simulated cards) | PaySim (simulated mobile money) |
|---|---|---|---|
| Best model (by time-ordered cross-validation, CV) | XGBoost | XGBoost | XGBoost |
| Test PR-AUC (random guess) | .778 (.0013) | .968 (.0039) | .414 (.0077) |
| Frauds caught / false alarms / missed | 68 / 9 / 29 | 2,098 / 1,651 / 47 | 2,605 / 5,657 / 1,653 |
| Money saved (cost-based threshold) | 71.2% | 97.5% | 85.2% |

- **Tree ensembles win.** XGBoost ranks first in cross-validation on all three datasets; on ULB and Sparkov, RF, AdaBoost and MLP follow closely. Fraud is usually several conditions at once (large amount, late at night, online category, a sudden burst of spending), which trees capture naturally. LR, Naive Bayes and the unsupervised methods (Isolation Forest, Autoencoder) trail far behind.
- **Feature engineering beats algorithm choice.** Leakage-free history features (8 per-card features on Sparkov, 7 per-recipient features on PaySim) add .06–.08 CV PR-AUC to the strong models, and removing them makes every CV fold worse. On Sparkov the test drop is similar (.08–.09); on PaySim the test effect is mixed.
- **Choose the threshold by cost, not by F1.** A threshold that minimizes expected cost (missed fraud amount + review cost per alert) halves Sparkov's total cost (59,268 → 28,447) even though F1 drops. On PaySim the savings rate rises from .685 to .852.
- **Resampling rarely helps.** Class weight, undersampling, SMOTE and ADASYN (training side only) give at most +.012 CV PR-AUC on Sparkov's tree models. On PaySim they lower CV PR-AUC for every model while test PR-AUC rises (+.10 for XGBoost), a CV/test disagreement discussed in the report.
- **Time order matters.** Shuffled K-fold CV overestimates Sparkov's PR-AUC by about .015 and underestimates its standard deviation by about 3–6×. On PaySim, training on only the most recent 25–50% of data beats using all of it.
- **Data leakage caught.** PaySim's balance columns reveal the label (in 97.8% of frauds the account is emptied, vs 0.0% of normal transactions); adding them back gives PR-AUC ≈ 1.0, so they are excluded.
- **Stacking is not worth it.** Stacking XGBoost + MLP + Autoencoder improves only Sparkov (+.008 PR-AUC, 28% fewer false alarms), so the final model stays a single XGBoost.

## Figures

**11 algorithms, 3 datasets** (black: cross-validation mean ± std; green: test)

![Algorithm comparison](results/report_figures/fig2_algorithms.png)

**Threshold rules and feature ablation**: (a) money saved on test by each threshold rule; (b) change in CV PR-AUC when the history features are removed, or PaySim's leaking balance columns are added back

![Thresholds and features](results/report_figures/fig4_threshold_features.png)

**Imbalance handling**: change in CV PR-AUC vs the natural class ratio (blue = better, orange = worse)

![Imbalance handling](results/report_figures/fig3_imbalance.png)

**What drives the Sparkov model** (SHAP)

<img src="results/report_figures/fig6_sparkov_shap.png" width="600" alt="Sparkov SHAP summary">

**Evaluation protocol**: time-based outer split; 5-fold `TimeSeriesSplit` inside the training period

![Evaluation protocol](results/report_figures/fig1_protocol.png)

More figures are in [results/report_figures/](results/report_figures/): PaySim volume drift, learning curves, shuffled vs time-ordered CV, stacking and PaySim SHAP.

## Datasets

| Dataset | Rows | Fraud rate | Period | Source |
|---|---|---|---|---|
| ULB Credit Card Fraud (real, European cardholders) | 284,807 | 0.17% | 2 days | [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Sparkov (simulated US card transactions) | 1,852,394 | 0.52% | 2019–2020 | [Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection) |
| PaySim (simulated mobile money; TRANSFER and CASH_OUT only) | 2,770,409 | 0.30% | 30 days | [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) |

The datasets are not stored in this repository; `src/download_data.py` fetches them.

## Methods

**Algorithms**: Logistic Regression, Naive Bayes, KNN, Decision Tree, SVM, Random Forest, AdaBoost, XGBoost, MLP (supervised); Isolation Forest and an Autoencoder (unsupervised, trained on normal transactions only); plus Stacking.

**Evaluation protocol**
- **Time-based split**: train on the past, test on the future; the test set is scored once, after every decision has been made.
- **Model selection** by 5-fold `TimeSeriesSplit` (validation always after training); best setting by mean PR-AUC, then refit on the full training set.
- **Primary metric: PR-AUC**, always shown next to its no-skill baseline (the fraud rate). ROC-AUC, Precision, Recall, F1, MCC and cost are also reported; accuracy only to show why it misleads.
- **Threshold** chosen on out-of-fold predictions, never on test, by minimum expected cost.
- **Imbalance handling** (class weight, undersampling, SMOTE, ADASYN) and scaling live inside an `imblearn` Pipeline, so they are fit on training folds only.
- **Leakage-free features**: history features use only strictly earlier transactions of the same card or account, never the label. An automated checker recomputes features from past rows only and perturbs future rows to prove that past features do not change.
- **Diagnostics**: train vs CV vs test scores, learning curves (random vs most-recent data), shuffled vs time-ordered CV, per-fold scores, feature importance (gain, permutation, SHAP), and case studies of true positives, false positives and missed frauds.

## Reproduce

```bash
conda create -n data_mining_final_project python=3.11 -y
conda activate data_mining_final_project
pip install -r requirements.txt
```

Put a Kaggle API token in a git-ignored `.env` file at the repo root (`KAGGLE_API_TOKEN=...`), then run from the repo root:

```bash
python src/download_data.py
python src/eda.py && python src/eda_paysim.py
python src/preprocess.py                                   # features for all 3 datasets
python .claude/skills/leakage-check/scripts/check_sparkov_leakage.py   # leakage checks
python .claude/skills/leakage-check/scripts/check_paysim_leakage.py

for ds in ulb sparkov paysim; do
  python src/baselines.py       --dataset $ds              # 11 algorithms
  python src/imbalance.py       --dataset $ds              # class weight / undersampling / SMOTE / ADASYN
  python src/thresholds.py      --dataset $ds              # threshold rules and cost
  python src/learning_curves.py --dataset $ds
  python src/final_model.py     --dataset $ds              # final XGBoost, cost sensitivity, SHAP, case studies
  python src/stacking.py        --dataset $ds              # uses the saved out-of-fold scores
done
python src/stacking.py --figure                            # stacking figure
python src/diagnostics_paysim.py                           # PaySim diagnostics (fold 4, re-weighted test)
python src/cv_shuffle.py                                   # shuffled vs time-ordered CV (Sparkov)
python src/ablation.py --dataset sparkov && python src/ablation.py --dataset paysim
python src/report_figures.py                               # figures in results/report_figures/
```

All random seeds are fixed (`random_state=42`). Every number in the report can be traced to a file under `results/`.

## Repository layout

```
├── report/report_full_en.pdf   # full report (English)
├── src/                        # download, EDA, preprocessing, models, experiments, figures
├── results/                    # result tables (CSV) and figures for every experiment
│   └── report_figures/         # figures used in the report
├── .claude/skills/             # reusable workflows: leakage check, experiment runner, step wrap-up
├── Progress.md                 # status and decision log
├── AGENTS.md                   # project rules (data, evaluation protocol, leakage rules)
└── requirements.txt
```

## AI usage

AI coding assistants (Claude Code) were used to write and check code, run experiments, make figures and draft the report. The topic, datasets and evaluation protocol were decided by the author, who also checked the final content. The full disclosure is in the report.
