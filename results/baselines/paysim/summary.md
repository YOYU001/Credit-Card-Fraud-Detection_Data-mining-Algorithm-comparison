# Baselines: paysim

Natural class ratio (no imbalance handling). CV = TimeSeriesSplit on the train period; best config by mean CV PR-AUC; threshold = max-F1 on out-of-fold scores; refit on the full train period; test scored once.

Test prevalence (no-skill PR-AUC) = 0.0077. Validation-fold prevalences are in the folds table.

## Folds

| fold | train_rows | train_frauds | train_fraud_pct | val_rows | val_frauds | val_fraud_pct |
|---|---|---|---|---|---|---|
| 1 | 369655 | 472 | 0.128 | 369650 | 1336 | 0.361 |
| 2 | 739305 | 1808 | 0.245 | 369650 | 474 | 0.128 |
| 3 | 1108955 | 2282 | 0.206 | 369650 | 591 | 0.16 |
| 4 | 1478605 | 2873 | 0.194 | 369650 | 570 | 0.154 |
| 5 | 1848255 | 3443 | 0.186 | 369650 | 512 | 0.139 |

## Results (test metrics at the OOF threshold)

| model | kind | best_params | train_rows_cap | cv_pr_auc | cv_per_fold | oof_p/r/f1 | train_pr_auc | test_pr_auc | test_roc_auc | threshold | precision | recall | f1 | mcc | accuracy | tp/fp/fn/tn | refit_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | supervised | C=1.0 | all | 0.140 ± 0.051 | 0.065 / 0.199 / 0.169 / 0.117 / 0.152 | 0.267/0.163/0.203 | 0.132 | 0.324 | 0.884 | 0.07773 | 0.599 | 0.257 | 0.359 | 0.389 | 0.9929 | 1093/732/3165/547514 | 2 |
| Naive Bayes | supervised | var_smoothing=1e-09 | all | 0.028 ± 0.015 | 0.053 / 0.024 / 0.027 / 0.017 / 0.017 | 0.046/0.242/0.077 | 0.025 | 0.127 | 0.895 | 0.9944 | 0.215 | 0.290 | 0.247 | 0.243 | 0.9863 | 1235/4522/3023/543724 | 1 |
| KNN | supervised | n_neighbors=5 | 200000 | 0.166 ± 0.084 | 0.164 / 0.267 / 0.199 / 0.037 / 0.162 | 0.261/0.225/0.242 | 1.000* | 0.301 | 0.701 | 0.3942 | 0.680 | 0.264 | 0.381 | 0.421 | 0.9934 | 1126/531/3132/547715 | 0 |
| Decision Tree | supervised | max_depth=12 | all | 0.251 ± 0.130 | 0.233 / 0.330 / 0.352 / 0.032 / 0.310 | 0.137/0.390/0.203 | 0.471 | 0.258 | 0.915 | 0.1351 | 0.415 | 0.461 | 0.437 | 0.433 | 0.9908 | 1962/2762/2296/545484 | 38 |
| SVM (RBF) | supervised | C=1.0 | 50000 | 0.264 ± 0.084 | 0.239 / 0.362 / 0.311 / 0.139 / 0.270 | 0.140/0.304/0.192 | 0.444 | 0.347 | 0.826 | -0.9478 | 0.575 | 0.303 | 0.397 | 0.415 | 0.9929 | 1292/955/2966/547291 | 2 |
| Random Forest | supervised | min_samples_leaf=10 | all | 0.309 ± 0.153 | 0.375 / 0.406 / 0.371 / 0.037 / 0.354 | 0.156/0.412/0.226 | 0.617 | 0.297 | 0.924 | 0.1338 | 0.391 | 0.477 | 0.429 | 0.427 | 0.9902 | 2029/3164/2229/545082 | 179 |
| AdaBoost | supervised | max_depth=3 | 300000 | 0.265 ± 0.096 | 0.276 / 0.322 / 0.340 / 0.100 / 0.284 | 0.332/0.286/0.307 | 0.333 | 0.458 | 0.938 | 0.457 | 0.681 | 0.344 | 0.457 | 0.481 | 0.9937 | 1465/687/2793/547559 | 233 |
| XGBoost | supervised | max_depth=4 | all | 0.388 ± 0.030 | 0.369 / 0.396 / 0.397 / 0.348 / 0.428 | 0.761/0.293/0.423 | 0.473 | 0.414 | 0.942 | 0.4345 | 0.495 | 0.362 | 0.418 | 0.420 | 0.9922 | 1540/1568/2718/546678 | 16 |
| MLP | supervised | alpha=0.0001 | all | 0.365 ± 0.111 | 0.373 / 0.437 / 0.427 / 0.170 / 0.417 | 0.358/0.320/0.338 | 0.457 | 0.442 | 0.936 | 0.2671 | 0.483 | 0.403 | 0.439 | 0.437 | 0.9921 | 1717/1840/2541/546406 | 136 |
| Isolation Forest | unsupervised | max_samples=4096 | all | 0.076 ± 0.021 | 0.053 / 0.067 / 0.091 / 0.065 / 0.104 | 0.103/0.180/0.131 | 0.068 | 0.256 | 0.910 | 0.6559 | 0.544 | 0.148 | 0.233 | 0.281 | 0.9925 | 631/528/3627/547718 | 5 |
| Autoencoder | unsupervised | bottleneck=8 | 300000 | 0.028 ± 0.017 | 0.003 / 0.027 / 0.052 / 0.027 / 0.029 | 0.004/0.090/0.008 | 0.003 | 0.017 | 0.562 | 0.1909 | 0.053 | 0.045 | 0.049 | 0.042 | 0.9864 | 192/3430/4066/544816 | 18 |

\* KNN (distance-weighted) scores its own training rows with distance 0, so its train PR-AUC is 1 by construction and is not evidence of overfitting. No-skill PR-AUC of each CV fold = its `val_fraud_pct` / 100 (folds table).

## All grid configs

| model | params | cv_pr_auc | chosen |
|---|---|---|---|
| Logistic Regression | C=0.01 | 0.139 ± 0.049 |  |
| Logistic Regression | C=1.0 | 0.140 ± 0.051 | ✓ |
| Naive Bayes | var_smoothing=1e-09 | 0.028 ± 0.015 | ✓ |
| Naive Bayes | var_smoothing=0.001 | 0.027 ± 0.014 |  |
| KNN | n_neighbors=5 | 0.166 ± 0.084 | ✓ |
| KNN | n_neighbors=25 | 0.137 ± 0.047 |  |
| Decision Tree | max_depth=6 | 0.214 ± 0.122 |  |
| Decision Tree | max_depth=12 | 0.251 ± 0.130 | ✓ |
| Decision Tree | max_depth=20 | 0.238 ± 0.124 |  |
| SVM (RBF) | C=0.1 | 0.262 ± 0.083 |  |
| SVM (RBF) | C=1.0 | 0.264 ± 0.084 | ✓ |
| Random Forest | min_samples_leaf=1 | 0.232 ± 0.135 |  |
| Random Forest | min_samples_leaf=10 | 0.309 ± 0.153 | ✓ |
| AdaBoost | max_depth=1 | 0.187 ± 0.087 |  |
| AdaBoost | max_depth=3 | 0.265 ± 0.096 | ✓ |
| XGBoost | max_depth=4 | 0.388 ± 0.030 | ✓ |
| XGBoost | max_depth=8 | 0.365 ± 0.028 |  |
| MLP | alpha=0.0001 | 0.365 ± 0.111 | ✓ |
| MLP | alpha=0.01 | 0.362 ± 0.118 |  |
| Isolation Forest | max_samples=256 | 0.069 ± 0.008 |  |
| Isolation Forest | max_samples=4096 | 0.076 ± 0.021 | ✓ |
| Autoencoder | bottleneck=4 | 0.002 ± 0.001 |  |
| Autoencoder | bottleneck=8 | 0.028 ± 0.017 | ✓ |
