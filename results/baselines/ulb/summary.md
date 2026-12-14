# Baselines: ulb

Natural class ratio (no imbalance handling). CV = TimeSeriesSplit on the train period; best config by mean CV PR-AUC; threshold = max-F1 on out-of-fold scores; refit on the full train period; test scored once.

Test prevalence (no-skill PR-AUC) = 0.0013. Validation-fold prevalences are in the folds table.

## Folds

| fold | train_rows | train_frauds | train_fraud_pct | val_rows | val_frauds | val_fraud_pct |
|---|---|---|---|---|---|---|
| 1 | 35052 | 103 | 0.294 | 35048 | 73 | 0.208 |
| 2 | 70100 | 176 | 0.251 | 35048 | 52 | 0.148 |
| 3 | 105148 | 228 | 0.217 | 35048 | 31 | 0.088 |
| 4 | 140196 | 259 | 0.185 | 35048 | 84 | 0.24 |
| 5 | 175244 | 343 | 0.196 | 35048 | 33 | 0.094 |

## Results (test metrics at the OOF threshold)

| model | kind | best_params | train_rows_cap | cv_pr_auc | cv_per_fold | oof_p/r/f1 | train_pr_auc | test_pr_auc | test_roc_auc | threshold | precision | recall | f1 | mcc | accuracy | tp/fp/fn/tn | refit_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | supervised | C=0.01 | all | 0.701 ± 0.093 | 0.708 / 0.727 / 0.570 / 0.827 / 0.673 | 0.739/0.696/0.717 | 0.748 | 0.725 | 0.978 | 0.04154 | 0.566 | 0.794 | 0.661 | 0.670 | 0.9989 | 77/59/20/73278 | 0 |
| Naive Bayes | supervised | var_smoothing=0.001 | all | 0.062 ± 0.032 | 0.077 / 0.066 / 0.029 / 0.106 / 0.034 | 0.074/0.744/0.134 | 0.076 | 0.050 | 0.962 | 1 | 0.059 | 0.732 | 0.109 | 0.205 | 0.9842 | 71/1133/26/72204 | 0 |
| KNN | supervised | n_neighbors=25 | all | 0.707 ± 0.027 | 0.669 / 0.740 / 0.717 / 0.717 / 0.694 | 0.817/0.755/0.785 | 1.000* | 0.777 | 0.922 | 0.1973 | 0.809 | 0.742 | 0.774 | 0.775 | 0.9994 | 72/17/25/73320 | 0 |
| Decision Tree | supervised | max_depth=6 | all | 0.696 ± 0.067 | 0.746 / 0.696 / 0.606 / 0.773 / 0.660 | 0.699/0.799/0.745 | 0.824 | 0.626 | 0.845 | 0.15 | 0.824 | 0.722 | 0.769 | 0.771 | 0.9994 | 70/15/27/73322 | 10 |
| SVM (RBF) | supervised | C=1.0 | 50000 | 0.647 ± 0.086 | 0.692 / 0.761 / 0.637 / 0.531 / 0.613 | 0.759/0.692/0.724 | 0.993 | 0.781 | 0.958 | -0.8336 | 0.826 | 0.784 | 0.804 | 0.804 | 0.9995 | 76/16/21/73321 | 3 |
| Random Forest | supervised | min_samples_leaf=1 | all | 0.775 ± 0.047 | 0.807 / 0.806 / 0.732 / 0.815 / 0.717 | 0.843/0.806/0.824 | 1.000 | 0.794 | 0.943 | 0.335 | 0.886 | 0.722 | 0.795 | 0.799 | 0.9995 | 70/9/27/73328 | 39 |
| AdaBoost | supervised | max_depth=3 | all | 0.784 ± 0.052 | 0.837 / 0.831 / 0.733 / 0.788 / 0.728 | 0.892/0.725/0.800 | 0.999 | 0.765 | 0.977 | 0.5126 | 0.890 | 0.670 | 0.765 | 0.772 | 0.9995 | 65/8/32/73329 | 849 |
| XGBoost | supervised | max_depth=8 | all | 0.796 ± 0.043 | 0.819 / 0.844 / 0.740 / 0.812 / 0.763 | 0.874/0.762/0.814 | 1.000 | 0.778 | 0.978 | 0.2811 | 0.883 | 0.701 | 0.782 | 0.787 | 0.9995 | 68/9/29/73328 | 1 |
| MLP | supervised | alpha=0.01 | all | 0.767 ± 0.051 | 0.801 / 0.829 / 0.701 / 0.768 / 0.736 | 0.859/0.714/0.780 | 0.967 | 0.798 | 0.959 | 0.7505 | 0.909 | 0.722 | 0.805 | 0.810 | 0.9995 | 70/7/27/73330 | 21 |
| Isolation Forest | unsupervised | max_samples=4096 | all | 0.172 ± 0.178 | 0.247 / 0.097 / 0.037 / 0.449 / 0.028 | 0.303/0.300/0.301 | 0.292 | 0.068 | 0.952 | 0.634 | 0.000 | 0.000 | 0.000 | -0.001 | 0.9975 | 0/85/97/73252 | 2 |
| Autoencoder | unsupervised | bottleneck=8 | all | 0.175 ± 0.193 | 0.105 / 0.125 / 0.090 / 0.515 / 0.040 | 0.222/0.374/0.278 | 0.286 | 0.090 | 0.962 | 9.055 | 0.109 | 0.227 | 0.147 | 0.156 | 0.9965 | 22/180/75/73157 | 12 |

\* KNN (distance-weighted) scores its own training rows with distance 0, so its train PR-AUC is 1 by construction and is not evidence of overfitting. No-skill PR-AUC of each CV fold = its `val_fraud_pct` / 100 (folds table).

## All grid configs

| model | params | cv_pr_auc | chosen |
|---|---|---|---|
| Logistic Regression | C=0.01 | 0.701 ± 0.093 | ✓ |
| Logistic Regression | C=1.0 | 0.613 ± 0.090 |  |
| Naive Bayes | var_smoothing=1e-09 | 0.060 ± 0.030 |  |
| Naive Bayes | var_smoothing=0.001 | 0.062 ± 0.032 | ✓ |
| KNN | n_neighbors=5 | 0.627 ± 0.040 |  |
| KNN | n_neighbors=25 | 0.707 ± 0.027 | ✓ |
| Decision Tree | max_depth=6 | 0.696 ± 0.067 | ✓ |
| Decision Tree | max_depth=12 | 0.693 ± 0.066 |  |
| Decision Tree | max_depth=20 | 0.691 ± 0.065 |  |
| SVM (RBF) | C=0.1 | 0.620 ± 0.078 |  |
| SVM (RBF) | C=1.0 | 0.647 ± 0.086 | ✓ |
| Random Forest | min_samples_leaf=1 | 0.775 ± 0.047 | ✓ |
| Random Forest | min_samples_leaf=10 | 0.768 ± 0.076 |  |
| AdaBoost | max_depth=1 | 0.678 ± 0.212 |  |
| AdaBoost | max_depth=3 | 0.784 ± 0.052 | ✓ |
| XGBoost | max_depth=4 | 0.795 ± 0.037 |  |
| XGBoost | max_depth=8 | 0.796 ± 0.043 | ✓ |
| MLP | alpha=0.0001 | 0.763 ± 0.050 |  |
| MLP | alpha=0.01 | 0.767 ± 0.051 | ✓ |
| Isolation Forest | max_samples=256 | 0.160 ± 0.174 |  |
| Isolation Forest | max_samples=4096 | 0.172 ± 0.178 | ✓ |
| Autoencoder | bottleneck=4 | 0.163 ± 0.179 |  |
| Autoencoder | bottleneck=8 | 0.175 ± 0.193 | ✓ |
