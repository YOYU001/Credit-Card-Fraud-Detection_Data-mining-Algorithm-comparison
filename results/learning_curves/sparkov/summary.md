# Learning curves: sparkov

Fixed validation = last TimeSeriesSplit fold (0.57% fraud). `random` = stratified subsample of the whole pool (mean of 3 seeds below 100%), `recent` = the newest rows before validation (its fraud count is NOT controlled; see last column). Values = validation PR-AUC; `train (random)` = PR-AUC on the rows fitted. Hyperparameters are the step-6 best, chosen with a CV that includes this validation period, so the absolute values are slightly optimistic; the shape of the curves is the point.

| model | frac | random | recent | train (random) | train frauds random / recent |
|---|---|---|---|---|---|
| Logistic Regression | 0.05 | 0.602 | 0.614 | 0.601 | 314 / 370 |
| Logistic Regression | 0.1 | 0.61 | 0.611 | 0.581 | 628 / 758 |
| Logistic Regression | 0.25 | 0.613 | 0.621 | 0.592 | 1570 / 1532 |
| Logistic Regression | 0.5 | 0.615 | 0.631 | 0.591 | 3141 / 3083 |
| Logistic Regression | 1.0 | 0.617 | 0.617 | 0.602 | 6281 / 6281 |
| Random Forest | 0.05 | 0.911 | 0.905 | 1.0 | 314 / 370 |
| Random Forest | 0.1 | 0.936 | 0.928 | 1.0 | 628 / 758 |
| Random Forest | 0.25 | 0.953 | 0.953 | 1.0 | 1570 / 1532 |
| Random Forest | 0.5 | 0.962 | 0.963 | 1.0 | 3141 / 3083 |
| Random Forest | 1.0 | 0.968 | 0.968 | 1.0 | 6281 / 6281 |
| XGBoost | 0.05 | 0.929 | 0.911 | 1.0 | 314 / 370 |
| XGBoost | 0.1 | 0.955 | 0.94 | 1.0 | 628 / 758 |
| XGBoost | 0.25 | 0.97 | 0.962 | 1.0 | 1570 / 1532 |
| XGBoost | 0.5 | 0.976 | 0.974 | 1.0 | 3141 / 3083 |
| XGBoost | 1.0 | 0.98 | 0.98 | 1.0 | 6281 / 6281 |
| MLP | 0.05 | 0.857 | 0.873 | 0.943 | 314 / 370 |
| MLP | 0.1 | 0.933 | 0.934 | 0.98 | 628 / 758 |
| MLP | 0.25 | 0.961 | 0.966 | 0.99 | 1570 / 1532 |
| MLP | 0.5 | 0.971 | 0.974 | 0.987 | 3141 / 3083 |
| MLP | 1.0 | 0.979 | 0.979 | 0.983 | 6281 / 6281 |
