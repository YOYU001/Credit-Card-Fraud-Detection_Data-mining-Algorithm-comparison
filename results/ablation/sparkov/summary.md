# sparkov feature-group ablation

Same protocol as step 6 (TimeSeriesSplit CV, same grid / caps / seeds, natural ratio, max-F1 OOF threshold, refit, one test score). Change = variant − all features (negative = the variant scores lower).

## no_history: No history features

Removed (8): `is_first_txn`, `log_secs_since_prev`, `n_txn_1h`, `n_txn_24h`, `n_txn_7d`, `amt_sum_24h`, `card_mean_amt_past`, `amt_to_card_mean`.

| variant | model | best params (all / variant) | CV all | CV variant | CV change | folds lower | test all | test variant | test change | test F1 all / variant | test recall all / variant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no_history | XGBoost | {'max_depth': 8} / {'max_depth': 8} | 0.970 ± 0.012 | 0.899 ± 0.018 | -0.071 | 5/5 | 0.968 | 0.874 | -0.094 | 0.922 / 0.818 | 0.915 / 0.795 |
| no_history | Random Forest | {'min_samples_leaf': 1} / {'min_samples_leaf': 1} | 0.951 ± 0.019 | 0.893 ± 0.020 | -0.058 | 5/5 | 0.95 | 0.874 | -0.076 | 0.904 / 0.843 | 0.862 / 0.788 |
| no_history | MLP | {'alpha': 0.01} / {'alpha': 0.0001} | 0.965 ± 0.014 | 0.899 ± 0.018 | -0.066 | 5/5 | 0.964 | 0.889 | -0.076 | 0.918 / 0.842 | 0.893 / 0.786 |
| no_history | Logistic Regression | {'C': 1.0} / {'C': 1.0} | 0.593 ± 0.042 | 0.427 ± 0.033 | -0.167 | 5/5 | 0.529 | 0.376 | -0.153 | 0.609 / 0.455 | 0.544 / 0.352 |

Per-fold CV PR-AUC (all → variant):

| model | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|
| XGBoost | 0.953 → 0.871 | 0.961 → 0.891 | 0.975 → 0.902 | 0.980 → 0.915 | 0.980 → 0.915 |
| Random Forest | 0.929 → 0.867 | 0.933 → 0.879 | 0.955 → 0.894 | 0.968 → 0.912 | 0.968 → 0.913 |
| MLP | 0.944 → 0.874 | 0.961 → 0.894 | 0.966 → 0.909 | 0.976 → 0.898 | 0.979 → 0.923 |
| Logistic Regression | 0.542 → 0.392 | 0.588 → 0.392 | 0.570 → 0.458 | 0.651 → 0.449 | 0.617 → 0.444 |
