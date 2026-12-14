# Stacking: sparkov

Meta-CV = time-ordered CV on the OOF rows (train folds 1..k, validate fold k+1; folds 2..5). Threshold = cost_global at C_a = 5.0 on the pooled meta-OOF scores. Test PR-AUC difference vs XGBoost with a paired bootstrap 95% CI (500 resamples; cluster bootstrap over cards). meta-CV PR-AUC is a model-selection score (C and the base models' hyper-parameters were chosen on the same folds), not an unbiased estimate.

| model | metacv_pr_auc | metacv_pr_auc_std | test_pr_auc | diff_vs_xgb | diff_ci_lo | diff_ci_hi | folds_better_than_xgb | alerts | tp | fp | fn | f1 | savings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| xgb | 0.9740 | 0.0081 | 0.9684 |  |  |  |  | 3697 | 2097 | 1600 | 48 | 0.7179 | 0.9751 |
| mlp | 0.9706 | 0.0071 | 0.9645 |  |  |  |  | 3827 | 2089 | 1738 | 56 | 0.6996 | 0.9762 |
| ae | 0.2814 | 0.0319 | 0.2079 |  |  |  |  | 28648 | 1650 | 26998 | 495 | 0.1072 | 0.7832 |
| xgb+mlp+ae | 0.9811 | 0.0057 | 0.9760 | 0.0076 | 0.0050 | 0.0100 | 4/4 | 3265 | 2105 | 1160 | 40 | 0.7782 | 0.9812 |
| xgb+mlp | 0.9813 | 0.0058 | 0.9762 | 0.0078 | 0.0050 | 0.0104 | 4/4 | 3363 | 2105 | 1258 | 40 | 0.7643 | 0.9808 |
| all 11 | 0.9807 | 0.0065 | 0.9757 | 0.0073 | 0.0048 | 0.0097 | 4/4 | 3202 | 2103 | 1099 | 42 | 0.7866 | 0.9799 |
| mean z (xgb+mlp+ae) | 0.9550 | 0.0119 | 0.9428 | -0.0256 | -0.0335 | -0.0191 | 0/4 | 5115 | 2101 | 3014 | 44 | 0.5788 | 0.9756 |

## Meta-learners (coefficients on standardised transformed scores)

- **xgb+mlp+ae**: C = 10.0; xgb +1.28, mlp +1.38, ae +0.00. Grid (meta-CV PR-AUC): C=0.01: 0.9809, C=0.1: 0.9811, C=1.0: 0.9811, C=10.0: 0.9811.
- **xgb+mlp**: C = 10.0; xgb +1.25, mlp +1.68. Grid (meta-CV PR-AUC): C=0.01: 0.9810, C=0.1: 0.9813, C=1.0: 0.9813, C=10.0: 0.9813.
- **all 11**: C = 0.1; lr -0.30, nb -0.09, knn +0.06, dt -0.02, svm +0.11, rf +0.16, ada +0.02, xgb +1.44, mlp +1.28, iforest +0.01, ae +0.02. Grid (meta-CV PR-AUC): C=0.01: 0.9802, C=0.1: 0.9807, C=1.0: 0.9806, C=10.0: 0.9806.

All single models (same folds 2..5):

| model | meta-CV PR-AUC | test PR-AUC |
|---|---|---|
| lr | 0.6064 | 0.5293 |
| nb | 0.3224 | 0.2544 |
| knn | 0.7968 | 0.7604 |
| dt | 0.8794 | 0.8669 |
| svm | 0.8649 | 0.8248 |
| rf | 0.9561 | 0.9497 |
| ada | 0.9419 | 0.9274 |
| xgb | 0.9740 | 0.9684 |
| mlp | 0.9706 | 0.9645 |
| iforest | 0.3115 | 0.2297 |
| ae | 0.2814 | 0.2079 |
