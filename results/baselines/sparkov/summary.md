# Baselines: sparkov

Natural class ratio (no imbalance handling). CV = TimeSeriesSplit on the train period; best config by mean CV PR-AUC; threshold = max-F1 on out-of-fold scores; refit on the full train period; test scored once.

Test prevalence (no-skill PR-AUC) = 0.0039. Validation-fold prevalences are in the folds table.

## Folds

| fold | train_rows | train_frauds | train_fraud_pct | val_rows | val_frauds | val_fraud_pct |
|---|---|---|---|---|---|---|
| 1 | 216115 | 1742 | 0.806 | 216112 | 1054 | 0.488 |
| 2 | 432227 | 2796 | 0.647 | 216112 | 1031 | 0.477 |
| 3 | 648339 | 3827 | 0.59 | 216112 | 1091 | 0.505 |
| 4 | 864451 | 4918 | 0.569 | 216112 | 1363 | 0.631 |
| 5 | 1080563 | 6281 | 0.581 | 216112 | 1225 | 0.567 |

## Results (test metrics at the OOF threshold)

| model | kind | best_params | train_rows_cap | cv_pr_auc | cv_per_fold | oof_p/r/f1 | train_pr_auc | test_pr_auc | test_roc_auc | threshold | precision | recall | f1 | mcc | accuracy | tp/fp/fn/tn | refit_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | supervised | C=1.0 | all | 0.593 ± 0.042 | 0.542 / 0.588 / 0.570 / 0.651 / 0.617 | 0.749/0.570/0.647 | 0.613 | 0.529 | 0.953 | 0.2152 | 0.692 | 0.544 | 0.609 | 0.612 | 0.9973 | 1167/519/978/553055 | 1 |
| Naive Bayes | supervised | var_smoothing=1e-09 | all | 0.309 ± 0.049 | 0.258 / 0.285 / 0.282 / 0.361 / 0.362 | 0.410/0.549/0.470 | 0.288 | 0.254 | 0.928 | 1 | 0.348 | 0.552 | 0.427 | 0.435 | 0.9943 | 1184/2223/961/551351 | 0 |
| KNN | supervised | n_neighbors=25 | 200000 | 0.789 ± 0.031 | 0.758 / 0.761 / 0.787 / 0.811 / 0.828 | 0.802/0.691/0.742 | 1.000* | 0.760 | 0.939 | 0.2108 | 0.780 | 0.661 | 0.716 | 0.717 | 0.9980 | 1418/400/727/553174 | 0 |
| Decision Tree | supervised | max_depth=20 | all | 0.864 ± 0.042 | 0.802 / 0.847 / 0.867 / 0.899 / 0.904 | 0.866/0.811/0.837 | 0.964 | 0.867 | 0.966 | 0.4545 | 0.861 | 0.809 | 0.834 | 0.834 | 0.9988 | 1735/279/410/553295 | 57 |
| SVM (RBF) | supervised | C=1.0 | 50000 | 0.853 ± 0.033 | 0.806 / 0.846 / 0.846 / 0.883 / 0.885 | 0.840/0.755/0.795 | 0.960 | 0.825 | 0.988 | -0.4919 | 0.846 | 0.703 | 0.768 | 0.771 | 0.9984 | 1508/274/637/553300 | 3 |
| Random Forest | supervised | min_samples_leaf=1 | all | 0.951 ± 0.019 | 0.929 / 0.933 / 0.955 / 0.968 / 0.968 | 0.953/0.875/0.912 | 1.000 | 0.950 | 0.994 | 0.38 | 0.950 | 0.862 | 0.904 | 0.904 | 0.9993 | 1848/97/297/553477 | 109 |
| AdaBoost | supervised | max_depth=3 | 300000 | 0.938 ± 0.016 | 0.923 / 0.929 / 0.929 / 0.952 / 0.958 | 0.918/0.854/0.885 | 0.985 | 0.927 | 0.998 | 0.4898 | 0.901 | 0.839 | 0.869 | 0.869 | 0.9990 | 1799/198/346/553376 | 480 |
| XGBoost | supervised | max_depth=8 | all | 0.970 ± 0.012 | 0.953 / 0.961 / 0.975 / 0.980 / 0.980 | 0.942/0.913/0.928 | 1.000 | 0.968 | 0.999 | 0.2254 | 0.929 | 0.915 | 0.922 | 0.922 | 0.9994 | 1962/150/183/553424 | 15 |
| MLP | supervised | alpha=0.01 | all | 0.965 ± 0.014 | 0.944 / 0.961 / 0.966 / 0.976 / 0.979 | 0.965/0.893/0.928 | 0.984 | 0.964 | 0.999 | 0.5399 | 0.946 | 0.893 | 0.918 | 0.919 | 0.9994 | 1915/110/230/553464 | 153 |
| Isolation Forest | unsupervised | max_samples=256 | all | 0.297 ± 0.073 | 0.240 / 0.309 / 0.243 / 0.276 / 0.418 | 0.339/0.285/0.310 | 0.345 | 0.230 | 0.908 | 0.5336 | 0.244 | 0.298 | 0.268 | 0.266 | 0.9937 | 640/1987/1505/551587 | 2 |
| Autoencoder | unsupervised | bottleneck=8 | 300000 | 0.263 ± 0.052 | 0.191 / 0.263 / 0.242 / 0.296 / 0.325 | 0.348/0.470/0.400 | 0.256 | 0.208 | 0.905 | 1.013 | 0.278 | 0.552 | 0.370 | 0.388 | 0.9927 | 1183/3074/962/550500 | 47 |

\* KNN (distance-weighted) scores its own training rows with distance 0, so its train PR-AUC is 1 by construction and is not evidence of overfitting. No-skill PR-AUC of each CV fold = its `val_fraud_pct` / 100 (folds table).

## All grid configs

| model | params | cv_pr_auc | chosen |
|---|---|---|---|
| Logistic Regression | C=0.01 | 0.590 ± 0.043 |  |
| Logistic Regression | C=1.0 | 0.593 ± 0.042 | ✓ |
| Naive Bayes | var_smoothing=1e-09 | 0.309 ± 0.049 | ✓ |
| Naive Bayes | var_smoothing=0.001 | 0.266 ± 0.044 |  |
| KNN | n_neighbors=5 | 0.773 ± 0.027 |  |
| KNN | n_neighbors=25 | 0.789 ± 0.031 | ✓ |
| Decision Tree | max_depth=6 | 0.803 ± 0.018 |  |
| Decision Tree | max_depth=12 | 0.862 ± 0.043 |  |
| Decision Tree | max_depth=20 | 0.864 ± 0.042 | ✓ |
| SVM (RBF) | C=0.1 | 0.773 ± 0.041 |  |
| SVM (RBF) | C=1.0 | 0.853 ± 0.033 | ✓ |
| Random Forest | min_samples_leaf=1 | 0.951 ± 0.019 | ✓ |
| Random Forest | min_samples_leaf=10 | 0.937 ± 0.025 |  |
| AdaBoost | max_depth=1 | 0.832 ± 0.019 |  |
| AdaBoost | max_depth=3 | 0.938 ± 0.016 | ✓ |
| XGBoost | max_depth=4 | 0.961 ± 0.013 |  |
| XGBoost | max_depth=8 | 0.970 ± 0.012 | ✓ |
| MLP | alpha=0.0001 | 0.962 ± 0.014 |  |
| MLP | alpha=0.01 | 0.965 ± 0.014 | ✓ |
| Isolation Forest | max_samples=256 | 0.297 ± 0.073 | ✓ |
| Isolation Forest | max_samples=4096 | 0.226 ± 0.104 |  |
| Autoencoder | bottleneck=4 | 0.255 ± 0.032 |  |
| Autoencoder | bottleneck=8 | 0.263 ± 0.052 | ✓ |
