# Credit Card Fraud Detection: Data Mining Algorithm Comparison

Final project for **ECE 50836 Introduction to Data Mining** (Purdue University, Fall 2026).

Fraudulent transactions are rare (well under 1% of all card transactions), so a model that predicts "not fraud" for everything already reaches over 99% accuracy while catching nothing. This project compares **11 data mining algorithms** for detecting fraud on **two datasets** (real anonymized data and simulated data with readable features), using an evaluation protocol that respects time order and avoids data leakage. It also studies how to handle the challenges of fraud data: class imbalance, temporal drift and feature engineering.

> 🚧 Work in progress. See [Progress.md](Progress.md) for the current status.

## Datasets

| Dataset | Rows | Fraud rate | Features | Source |
|---|---|---|---|---|
| ULB Credit Card Fraud (2013, real) | 284,807 | 0.172% | `Time`, `Amount`, `V1`–`V28` (PCA-anonymized) | [OpenML 1597](https://www.openml.org/d/1597) / [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Sparkov (simulated, 2019–2020) | ~1.85M | ~0.5% | amount, merchant category, time, location, customer age, … | [Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection) |
| PaySim (optional) | ~6.3M | ~0.13% | mobile money transfers | [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) |

Data files are not stored in this repository. The download script fetches them.

## Algorithms

| Supervised classification | Unsupervised anomaly detection |
|---|---|
| Logistic Regression, Naive Bayes, KNN, Decision Tree, SVM, Random Forest, AdaBoost, XGBoost, MLP | Isolation Forest, Autoencoder |

Plus a final **Stacking** experiment: does combining models beat the best single model?

## Evaluation protocol

- **Time-based split**: train on the past, test on the future. The test set is used only once.
- **Inner CV with `TimeSeriesSplit`**: validation folds always come after their training folds in time. The project also measures how much shuffled K-fold CV inflates the score.
- **Imbalance handling only on training folds**: class weights, undersampling, SMOTE and ADASYN run inside the pipeline.
- **Metrics**: PR-AUC (primary, reported next to its no-skill baseline), ROC-AUC, Precision, Recall, F1, MCC, confusion matrix and cost-based threshold. Accuracy is reported only to show why it is misleading.
- **Overfitting checks**: train vs CV vs test scores, plus learning curves.
- **Case studies**: true positives, true negatives, false positives and false negatives, plus feature importance (SHAP).
- **Leakage-safe feature engineering** on Sparkov: per-card history features use only strictly earlier transactions and never the label. An automated check verifies this.

## Setup

```bash
conda create -n data_mining_final_project python=3.11 -y
conda activate data_mining_final_project
pip install -r requirements.txt
```

Kaggle access: create an API token at kaggle.com → Settings → API, then put it in a `.env` file at the repo root:

```
KAGGLE_API_TOKEN=your_token_here
```

`.env` is git-ignored. Never commit it.

## Repository layout

```
├── AGENTS.md          # project rules for AI coding agents
├── CLAUDE.md          # points Claude Code to AGENTS.md
├── Progress.md        # status and decision log
├── requirements.txt
├── src/               # download, preprocessing, models, evaluation (in progress)
├── results/           # tables and figures (in progress)
└── data/              # datasets (git-ignored)
```

## AI usage

This project uses AI coding assistants (Claude Code) for planning, code and documentation. The final report includes the full AI usage disclosure statement required by the course.
