# Stacking: paysim

Meta-CV = time-ordered CV on the OOF rows (train folds 1..k, validate fold k+1; folds 2..5). Threshold = cost_global at C_a = 18000 on the pooled meta-OOF scores. Test PR-AUC difference vs XGBoost with a paired bootstrap 95% CI (500 resamples; cluster bootstrap over destination accounts). meta-CV PR-AUC is a model-selection score (C and the base models' hyper-parameters were chosen on the same folds), not an unbiased estimate.

| model | metacv_pr_auc | metacv_pr_auc_std | test_pr_auc | diff_vs_xgb | diff_ci_lo | diff_ci_hi | folds_better_than_xgb | alerts | tp | fp | fn | f1 | savings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| xgb | 0.3925 | 0.0285 | 0.4144 |  |  |  |  | 5942 | 2292 | 3650 | 1966 | 0.4494 | 0.8169 |
| mlp | 0.3627 | 0.1114 | 0.4422 |  |  |  |  | 5512 | 2283 | 3229 | 1975 | 0.4673 | 0.8273 |
| ae | 0.0339 | 0.0104 | 0.0166 |  |  |  |  | 53531 | 881 | 52650 | 3377 | 0.0305 | 0.2303 |
| xgb+mlp+ae | 0.3742 | 0.0991 | 0.4272 | 0.0128 | 0.0113 | 0.0141 | 2/4 | 4372 | 1967 | 2405 | 2291 | 0.4559 | 0.7829 |
| xgb+mlp | 0.3820 | 0.0921 | 0.4272 | 0.0127 | 0.0113 | 0.0141 | 3/4 | 4497 | 2007 | 2490 | 2251 | 0.4585 | 0.7907 |
| all 11 | 0.3753 | 0.1017 | 0.4389 | 0.0245 | 0.0209 | 0.0280 | 2/4 | 4258 | 1977 | 2281 | 2281 | 0.4643 | 0.7317 |
| mean z (xgb+mlp+ae) | 0.3836 | 0.0734 | 0.4244 | 0.0100 | 0.0061 | 0.0142 | 2/4 | 7947 | 2580 | 5367 | 1678 | 0.4228 | 0.8600 |

## Meta-learners (coefficients on standardised transformed scores)

- **xgb+mlp+ae**: C = 0.01; xgb +1.26, mlp +0.26, ae -0.07. Grid (meta-CV PR-AUC): C=0.01: 0.3742, C=0.1: 0.3717, C=1.0: 0.3715, C=10.0: 0.3714.
- **xgb+mlp**: C = 0.01; xgb +1.25, mlp +0.26. Grid (meta-CV PR-AUC): C=0.01: 0.3820, C=0.1: 0.3807, C=1.0: 0.3806, C=10.0: 0.3806.
- **all 11**: C = 0.1; lr +0.27, nb -0.33, knn -0.06, dt -0.09, svm +0.03, rf -0.32, ada -0.26, xgb +1.08, mlp +0.66, iforest +0.62, ae -0.29. Grid (meta-CV PR-AUC): C=0.01: 0.3750, C=0.1: 0.3753, C=1.0: 0.3749, C=10.0: 0.3746.

All single models (same folds 2..5):

| model | meta-CV PR-AUC | test PR-AUC |
|---|---|---|
| lr | 0.1591 | 0.3244 |
| nb | 0.0213 | 0.1269 |
| knn | 0.1665 | 0.3014 |
| dt | 0.2560 | 0.2580 |
| svm | 0.2704 | 0.3474 |
| rf | 0.2921 | 0.2973 |
| ada | 0.2618 | 0.4581 |
| xgb | 0.3925 | 0.4144 |
| mlp | 0.3627 | 0.4422 |
| iforest | 0.0817 | 0.2563 |
| ae | 0.0339 | 0.0166 |
