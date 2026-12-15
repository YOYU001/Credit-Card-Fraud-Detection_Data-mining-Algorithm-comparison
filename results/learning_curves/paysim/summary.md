# Learning curves: paysim

Fixed validation = last TimeSeriesSplit fold (0.14% fraud). `random` = stratified subsample of the whole pool (mean of 3 seeds below 100%), `recent` = the newest rows before validation (its fraud count is NOT controlled; see last column). Values = validation PR-AUC; `train (random)` = PR-AUC on the rows fitted. Hyperparameters are the step-6 best, chosen with a CV that includes this validation period, so the absolute values are slightly optimistic; the shape of the curves is the point.

| model | frac | random | recent | train (random) | train frauds random / recent |
|---|---|---|---|---|---|
| Logistic Regression | 0.05 | 0.152 | 0.011 | 0.17 | 172 / 54 |
| Logistic Regression | 0.1 | 0.146 | 0.174 | 0.143 | 344 / 264 |
| Logistic Regression | 0.25 | 0.153 | 0.183 | 0.13 | 861 / 772 |
| Logistic Regression | 0.5 | 0.153 | 0.172 | 0.127 | 1722 / 1380 |
| Logistic Regression | 1.0 | 0.152 | 0.152 | 0.148 | 3443 / 3443 |
| Random Forest | 0.05 | 0.244 | 0.073 | 0.545 | 172 / 54 |
| Random Forest | 0.1 | 0.302 | 0.417 | 0.543 | 344 / 264 |
| Random Forest | 0.25 | 0.368 | 0.455 | 0.584 | 861 / 772 |
| Random Forest | 0.5 | 0.377 | 0.442 | 0.598 | 1722 / 1380 |
| Random Forest | 1.0 | 0.354 | 0.354 | 0.587 | 3443 / 3443 |
| XGBoost | 0.05 | 0.31 | 0.064 | 0.775 | 172 / 54 |
| XGBoost | 0.1 | 0.367 | 0.438 | 0.629 | 344 / 264 |
| XGBoost | 0.25 | 0.407 | 0.483 | 0.526 | 861 / 772 |
| XGBoost | 0.5 | 0.414 | 0.463 | 0.493 | 1722 / 1380 |
| XGBoost | 1.0 | 0.428 | 0.428 | 0.443 | 3443 / 3443 |
| MLP | 0.05 | 0.333 | 0.009 | 0.427 | 172 / 54 |
| MLP | 0.1 | 0.376 | 0.439 | 0.426 | 344 / 264 |
| MLP | 0.25 | 0.407 | 0.472 | 0.422 | 861 / 772 |
| MLP | 0.5 | 0.43 | 0.49 | 0.424 | 1722 / 1380 |
| MLP | 1.0 | 0.417 | 0.417 | 0.42 | 3443 / 3443 |
