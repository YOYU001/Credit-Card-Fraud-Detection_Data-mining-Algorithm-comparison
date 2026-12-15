# paysim feature-group ablation

Same protocol as step 6 (TimeSeriesSplit CV, same grid / caps / seeds, natural ratio, max-F1 OOF threshold, refit, one test score). Change = variant − all features (negative = the variant scores lower).

## no_history: No destination history

Removed (7): `dest_is_new`, `log_dest_n_past`, `dest_n_24h`, `log_dest_amt_sum_24h`, `log_dest_mean_amt_past`, `log_amt_to_dest_mean`, `log_steps_since_dest_prev`.

| variant | model | best params (all / variant) | CV all | CV variant | CV change | folds lower | test all | test variant | test change | test F1 all / variant | test recall all / variant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no_history | XGBoost | {'max_depth': 4} / {'max_depth': 4} | 0.388 ± 0.030 | 0.304 ± 0.032 | -0.084 | 5/5 | 0.414 | 0.418 | 0.003 | 0.418 / 0.456 | 0.362 / 0.351 |
| no_history | Random Forest | {'min_samples_leaf': 10} / {'min_samples_leaf': 10} | 0.309 ± 0.153 | 0.230 ± 0.112 | -0.079 | 5/5 | 0.297 | 0.382 | 0.085 | 0.429 / 0.461 | 0.477 / 0.359 |
| no_history | MLP | {'alpha': 0.0001} / {'alpha': 0.0001} | 0.365 ± 0.111 | 0.284 ± 0.139 | -0.081 | 5/5 | 0.442 | 0.418 | -0.024 | 0.439 / 0.459 | 0.403 / 0.371 |
| no_history | Logistic Regression | {'C': 1.0} / {'C': 1.0} | 0.140 ± 0.051 | 0.051 ± 0.025 | -0.089 | 5/5 | 0.324 | 0.16 | -0.164 | 0.359 / 0.255 | 0.257 / 0.216 |

Per-fold CV PR-AUC (all → variant):

| model | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|
| XGBoost | 0.369 → 0.285 | 0.396 → 0.322 | 0.397 → 0.268 | 0.348 → 0.295 | 0.428 → 0.350 |
| Random Forest | 0.375 → 0.280 | 0.406 → 0.306 | 0.371 → 0.278 | 0.037 → 0.031 | 0.354 → 0.254 |
| MLP | 0.373 → 0.357 | 0.437 → 0.351 | 0.427 → 0.304 | 0.170 → 0.040 | 0.417 → 0.369 |
| Logistic Regression | 0.065 → 0.025 | 0.199 → 0.091 | 0.169 → 0.054 | 0.117 → 0.039 | 0.152 → 0.046 |

## with_balances: + forbidden balance columns

Added (6): `demo_log_oldbalanceOrg`, `demo_log_newbalanceOrig`, `demo_log_oldbalanceDest`, `demo_log_newbalanceDest`, `demo_err_orig`, `demo_err_dest`.

| variant | model | best params (all / variant) | CV all | CV variant | CV change | folds lower | test all | test variant | test change | test F1 all / variant | test recall all / variant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| with_balances | XGBoost | {'max_depth': 4} / {'max_depth': 4} | 0.388 ± 0.030 | 0.997 ± 0.003 | 0.609 | 0/5 | 0.414 | 1.0 | 0.585 | 0.418 / 0.996 | 0.362 / 0.995 |
| with_balances | Random Forest | {'min_samples_leaf': 10} / {'min_samples_leaf': 10} | 0.309 ± 0.153 | 0.998 ± 0.002 | 0.689 | 0/5 | 0.297 | 1.0 | 0.703 | 0.429 / 1.000 | 0.477 / 1.000 |
| with_balances | MLP | {'alpha': 0.0001} / {'alpha': 0.01} | 0.365 ± 0.111 | 0.905 ± 0.013 | 0.54 | 0/5 | 0.442 | 0.959 | 0.516 | 0.439 / 0.900 | 0.403 / 0.822 |
| with_balances | Logistic Regression | {'C': 1.0} / {'C': 1.0} | 0.140 ± 0.051 | 0.815 ± 0.029 | 0.675 | 0/5 | 0.324 | 0.916 | 0.592 | 0.359 / 0.852 | 0.257 / 0.763 |

Per-fold CV PR-AUC (all → variant):

| model | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|
| XGBoost | 0.369 → 0.998 | 0.396 → 0.994 | 0.397 → 0.993 | 0.348 → 0.999 | 0.428 → 0.999 |
| Random Forest | 0.375 → 0.999 | 0.406 → 0.996 | 0.371 → 0.995 | 0.037 → 1.000 | 0.354 → 1.000 |
| MLP | 0.373 → 0.899 | 0.437 → 0.910 | 0.427 → 0.888 | 0.170 → 0.922 | 0.417 → 0.904 |
| Logistic Regression | 0.065 → 0.772 | 0.199 → 0.832 | 0.169 → 0.821 | 0.117 → 0.848 | 0.152 → 0.803 |
