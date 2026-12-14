# Shuffled CV vs TimeSeriesSplit (Sparkov, labelled bonus experiment)

Same models and hyperparameters (step-6 best). CV PR-AUC mean ± std over 5 folds; 'x − test' = optimism of that CV relative to the locked test score (the main measure). Shuffled folds train on 80% of the period, TimeSeriesSplit folds on 1/6 … 5/6 (mean 50%), so a part of 'shuffled − TSS mean' is a training-size effect; the TSS last fold (5/6) is the closest-size comparison. Hyperparameters were chosen with the TSS CV, which slightly favours the TSS columns.

| model | TimeSeriesSplit | tss − test | TSS last fold (5/6 of period) | tss_last − test | Shuffled StratifiedKFold | shuffled − test | Shuffled, grouped by card | shuffled_grouped − test | Locked test |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.593 ± 0.042 | +0.064 | 0.617 | +0.087 | 0.604 ± 0.017 | +0.075 | 0.606 ± 0.011 | +0.076 | 0.529 |
| Random Forest | 0.951 ± 0.019 | +0.001 | 0.968 | +0.018 | 0.965 ± 0.003 | +0.015 | 0.962 ± 0.006 | +0.013 | 0.950 |
| XGBoost | 0.970 ± 0.012 | +0.001 | 0.980 | +0.012 | 0.985 ± 0.002 | +0.016 | 0.980 ± 0.005 | +0.011 | 0.968 |
| MLP | 0.965 ± 0.014 | +0.001 | 0.979 | +0.015 | 0.976 ± 0.004 | +0.012 | 0.975 ± 0.006 | +0.011 | 0.964 |

Folds of `shuffled`: fold 1: 1501 frauds, 975/975 validation cards also in training; fold 2: 1501 frauds, 977/977 validation cards also in training; fold 3: 1501 frauds, 969/969 validation cards also in training; fold 4: 1501 frauds, 973/973 validation cards also in training; fold 5: 1502 frauds, 974/974 validation cards also in training

Folds of `shuffled_grouped`: fold 1: 1501 frauds, 0/197 validation cards also in training; fold 2: 1504 frauds, 0/197 validation cards also in training; fold 3: 1501 frauds, 0/196 validation cards also in training; fold 4: 1499 frauds, 0/196 validation cards also in training; fold 5: 1501 frauds, 0/197 validation cards also in training
