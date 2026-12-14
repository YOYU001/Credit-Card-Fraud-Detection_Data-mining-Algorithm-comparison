# Learning curves: ulb

Fixed validation = last TimeSeriesSplit fold (0.09% fraud). `random` = stratified subsample of the whole pool (mean of 3 seeds below 100%), `recent` = the newest rows before validation (its fraud count is NOT controlled; see last column). Values = validation PR-AUC; `train (random)` = PR-AUC on the rows fitted. Hyperparameters are the step-6 best, chosen with a CV that includes this validation period, so the absolute values are slightly optimistic; the shape of the curves is the point.

| model | frac | random | recent | train (random) | train frauds random / recent |
|---|---|---|---|---|---|
| Logistic Regression | 0.05 | 0.647 | nan | 0.871 | 17 / skipped (<5) |
| Logistic Regression | 0.1 | 0.686 | 0.659 | 0.844 | 34 / 5 |
| Logistic Regression | 0.25 | 0.66 | 0.72 | 0.791 | 86 / 86 |
| Logistic Regression | 0.5 | 0.668 | 0.748 | 0.773 | 172 / 137 |
| Logistic Regression | 1.0 | 0.673 | 0.673 | 0.76 | 343 / 343 |
| Random Forest | 0.05 | 0.621 | nan | 1.0 | 17 / skipped (<5) |
| Random Forest | 0.1 | 0.606 | 0.558 | 1.0 | 34 / 5 |
| Random Forest | 0.25 | 0.669 | 0.651 | 1.0 | 86 / 86 |
| Random Forest | 0.5 | 0.703 | 0.715 | 1.0 | 172 / 137 |
| Random Forest | 1.0 | 0.717 | 0.717 | 1.0 | 343 / 343 |
| XGBoost | 0.05 | 0.678 | nan | 1.0 | 17 / skipped (<5) |
| XGBoost | 0.1 | 0.708 | 0.644 | 1.0 | 34 / 5 |
| XGBoost | 0.25 | 0.732 | 0.725 | 1.0 | 86 / 86 |
| XGBoost | 0.5 | 0.74 | 0.769 | 1.0 | 172 / 137 |
| XGBoost | 1.0 | 0.763 | 0.763 | 1.0 | 343 / 343 |
| MLP | 0.05 | 0.627 | nan | 0.906 | 17 / skipped (<5) |
| MLP | 0.1 | 0.643 | 0.155 | 0.907 | 34 / 5 |
| MLP | 0.25 | 0.723 | 0.731 | 0.926 | 86 / 86 |
| MLP | 0.5 | 0.732 | 0.75 | 0.962 | 172 / 137 |
| MLP | 1.0 | 0.736 | 0.736 | 0.935 | 343 / 343 |
