# Stacking: ulb

Meta-CV = time-ordered CV on the OOF rows (train folds 1..k, validate fold k+1; folds 2..5). Threshold = cost_global at C_a = 5.0 on the pooled meta-OOF scores. Test PR-AUC difference vs XGBoost with a paired bootstrap 95% CI (500 resamples; row bootstrap (no card id)). meta-CV PR-AUC is a model-selection score (C and the base models' hyper-parameters were chosen on the same folds), not an unbiased estimate.

| model | metacv_pr_auc | metacv_pr_auc_std | test_pr_auc | diff_vs_xgb | diff_ci_lo | diff_ci_hi | folds_better_than_xgb | alerts | tp | fp | fn | f1 | savings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| xgb | 0.7899 | 0.0408 | 0.7775 |  |  |  |  | 77 | 68 | 9 | 29 | 0.7816 | 0.7120 |
| mlp | 0.7586 | 0.0472 | 0.7977 |  |  |  |  | 227 | 79 | 148 | 18 | 0.4877 | 0.7244 |
| ae | 0.1925 | 0.1887 | 0.0896 |  |  |  |  | 767 | 71 | 696 | 26 | 0.1644 | 0.4014 |
| xgb+mlp+ae | 0.7948 | 0.0410 | 0.7967 | 0.0191 | 0.0082 | 0.0325 | 2/4 | 75 | 69 | 6 | 28 | 0.8023 | 0.7298 |
| xgb+mlp | 0.7923 | 0.0349 | 0.7879 | 0.0103 | 0.0035 | 0.0182 | 3/4 | 70 | 66 | 4 | 31 | 0.7904 | 0.6078 |
| all 11 | 0.7972 | 0.0357 | 0.8003 | 0.0227 | 0.0092 | 0.0391 | 3/4 | 75 | 70 | 5 | 27 | 0.8140 | 0.7061 |
| mean z (xgb+mlp+ae) | 0.7956 | 0.0507 | 0.8031 | 0.0255 | 0.0113 | 0.0428 | 2/4 | 161 | 78 | 83 | 19 | 0.6047 | 0.7214 |

## Meta-learners (coefficients on standardised transformed scores)

- **xgb+mlp+ae**: C = 0.1; xgb +0.82, mlp +0.39, ae +0.44. Grid (meta-CV PR-AUC): C=0.01: 0.7947, C=0.1: 0.7948, C=1.0: 0.7947, C=10.0: 0.7947.
- **xgb+mlp**: C = 10.0; xgb +1.11, mlp +0.26. Grid (meta-CV PR-AUC): C=0.01: 0.7906, C=0.1: 0.7913, C=1.0: 0.7922, C=10.0: 0.7923.
- **all 11**: C = 0.1; lr +0.19, nb -0.04, knn +0.02, dt +0.18, svm -0.01, rf +0.25, ada +0.22, xgb +0.63, mlp +0.25, iforest +0.02, ae +0.16. Grid (meta-CV PR-AUC): C=0.01: 0.7927, C=0.1: 0.7972, C=1.0: 0.7948, C=10.0: 0.7925.

All single models (same folds 2..5):

| model | meta-CV PR-AUC | test PR-AUC |
|---|---|---|
| lr | 0.6995 | 0.7247 |
| nb | 0.0587 | 0.0504 |
| knn | 0.7170 | 0.7775 |
| dt | 0.6837 | 0.6256 |
| svm | 0.6354 | 0.7812 |
| rf | 0.7674 | 0.7938 |
| ada | 0.7700 | 0.7650 |
| xgb | 0.7899 | 0.7775 |
| mlp | 0.7586 | 0.7977 |
| iforest | 0.1528 | 0.0677 |
| ae | 0.1925 | 0.0896 |
