# Final model: paysim

XGBoost {'max_depth': 4}, natural class ratio, refit on the whole train period (as step 6). Decision rule: alert if score ≥ 0.0330, the threshold minimising the OOF cost at C_a = 18000 (missed fraud = its amount, alert = C_a). Refit vs saved step-6 test scores: max |diff| = 0.0e+00.

Test: PR-AUC 0.414, ROC-AUC 0.942, alerts 8,262 (1.50%), TP 2605, FP 5657, FN 1653, precision 0.315, recall 0.612, F1 0.416, MCC 0.433, cost 991,406,765, savings 0.852 (max-F1 rule: F1 0.418, savings 0.685).

## Cost sensitivity (final model)

| C_a | rule | threshold | alerts | alert_rate_% | tp | fp | fn | precision | recall | f1 | cost | savings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3600.0 | max_f1 | 0.4345 | 3108 | 0.563 | 1540 | 1568 | 2718 | 0.495 | 0.362 | 0.418 | 2063723675.0 | 0.692 |
| 3600.0 | cost_global | 0.008938 | 20085 | 3.635 | 3437 | 16648 | 821 | 0.171 | 0.807 | 0.282 | 263375138.0 | 0.961 |
| 3600.0 | cost_amount_aware | 2926 | 17531 | 3.173 | 3096 | 14435 | 1162 | 0.177 | 0.727 | 0.284 | 250794920.0 | 0.963 |
| 3600.0 | oracle | 0.003628 | 25186 | 4.559 | 3528 | 21658 | 730 | 0.14 | 0.829 | 0.24 | 242416236.0 | 0.964 |
| 18000.0 | max_f1 | 0.4345 | 3108 | 0.563 | 1540 | 1568 | 2718 | 0.495 | 0.362 | 0.418 | 2108478875.0 | 0.685 |
| 18000.0 | cost_global | 0.03303 | 8262 | 1.495 | 2605 | 5657 | 1653 | 0.315 | 0.612 | 0.416 | 991406765.0 | 0.852 |
| 18000.0 | cost_amount_aware | 2.642e+04 | 5901 | 1.068 | 2150 | 3751 | 2108 | 0.364 | 0.505 | 0.423 | 694833183.0 | 0.896 |
| 18000.0 | oracle | 0.008889 | 20176 | 3.652 | 3445 | 16731 | 813 | 0.171 | 0.809 | 0.282 | 547754190.0 | 0.918 |
| 72000.0 | max_f1 | 0.4345 | 3108 | 0.563 | 1540 | 1568 | 2718 | 0.495 | 0.362 | 0.418 | 2276310875.0 | 0.66 |
| 72000.0 | cost_global | 0.1003 | 4959 | 0.898 | 2107 | 2852 | 2151 | 0.425 | 0.495 | 0.457 | 1589203435.0 | 0.763 |
| 72000.0 | cost_amount_aware | 8.37e+04 | 3780 | 0.684 | 1792 | 1988 | 2466 | 0.474 | 0.421 | 0.446 | 1119555457.0 | 0.833 |
| 72000.0 | oracle | 0.01716 | 11550 | 2.09 | 2963 | 8587 | 1295 | 0.257 | 0.696 | 0.375 | 1323078678.0 | 0.803 |
| 180000.0 | max_f1 | 0.4345 | 3108 | 0.563 | 1540 | 1568 | 2718 | 0.495 | 0.362 | 0.418 | 2611974875.0 | 0.61 |
| 180000.0 | cost_global | 0.2153 | 3996 | 0.723 | 1823 | 2173 | 2435 | 0.456 | 0.428 | 0.442 | 2319517441.0 | 0.654 |
| 180000.0 | cost_amount_aware | 3.119e+05 | 1790 | 0.324 | 1378 | 412 | 2880 | 0.77 | 0.324 | 0.456 | 1743828563.0 | 0.74 |
| 180000.0 | oracle | 0.1058 | 4884 | 0.884 | 2096 | 2788 | 2162 | 0.429 | 0.492 | 0.459 | 2119181876.0 | 0.684 |

## Savings by rule, all checked models

| model | C_a | max_f1 | cost_global | cost_amount_aware | oracle |
|---|---|---|---|---|---|
| Logistic Regression | 3600.0 | 0.451 | 0.89 | 0.933 | 0.901 |
| Logistic Regression | 18000.0 | 0.447 | 0.692 | 0.845 | 0.785 |
| Logistic Regression | 72000.0 | 0.432 | 0.528 | 0.692 | 0.622 |
| Logistic Regression | 180000.0 | 0.403 | 0.406 | 0.52 | 0.483 |
| MLP | 3600.0 | 0.729 | 0.957 | 0.958 | 0.966 |
| MLP | 18000.0 | 0.721 | 0.827 | 0.897 | 0.917 |
| MLP | 72000.0 | 0.693 | 0.752 | 0.827 | 0.825 |
| MLP | 180000.0 | 0.636 | 0.639 | 0.734 | 0.709 |
| Random Forest | 3600.0 | 0.814 | 0.882 | 0.926 | 0.932 |
| Random Forest | 18000.0 | 0.802 | 0.81 | 0.876 | 0.863 |
| Random Forest | 72000.0 | 0.761 | 0.762 | 0.796 | 0.774 |
| Random Forest | 180000.0 | 0.677 | 0.675 | 0.746 | 0.678 |
| XGBoost | 3600.0 | 0.692 | 0.961 | 0.963 | 0.964 |
| XGBoost | 18000.0 | 0.685 | 0.852 | 0.896 | 0.918 |
| XGBoost | 72000.0 | 0.66 | 0.763 | 0.833 | 0.803 |
| XGBoost | 180000.0 | 0.61 | 0.654 | 0.74 | 0.684 |

Stability checks:

- C_a = 3600: cost_global ≥ max-F1 savings for 4/4 models; amount-aware ≥ cost_global for 4/4; ranking by cost_global savings: XGBoost > MLP > Logistic Regression > Random Forest; cost_global gap to test oracle: Logistic Regression 0.011, MLP 0.008, Random Forest 0.050, XGBoost 0.003
- C_a = 18000: cost_global ≥ max-F1 savings for 4/4 models; amount-aware ≥ cost_global for 4/4; ranking by cost_global savings: XGBoost > MLP > Random Forest > Logistic Regression; cost_global gap to test oracle: Logistic Regression 0.093, MLP 0.090, Random Forest 0.054, XGBoost 0.066
- C_a = 72000: cost_global ≥ max-F1 savings for 4/4 models; amount-aware ≥ cost_global for 4/4; ranking by cost_global savings: XGBoost > Random Forest > MLP > Logistic Regression; cost_global gap to test oracle: Logistic Regression 0.094, MLP 0.073, Random Forest 0.012, XGBoost 0.040
- C_a = 180000: cost_global ≥ max-F1 savings for 3/4 models; amount-aware ≥ cost_global for 4/4; ranking by cost_global savings: Random Forest > XGBoost > MLP > Logistic Regression; cost_global gap to test oracle: Logistic Regression 0.077, MLP 0.070, Random Forest 0.003, XGBoost 0.030

## Drift of the cost-optimal threshold (final model)

Per-fold OOF cost-optimal thresholds, the pooled OOF threshold used, and the test-optimal one:

| C_a | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | pooled OOF (used) | test oracle |
|---|---|---|---|---|---|---|---|
| 3600.0 | 0.0025 | 0.0342 | 0.0097 | 0.0088 | 0.0095 | 0.0089 | 0.0036 |
| 18000.0 | 0.0206 | 0.1205 | 0.0589 | 0.0445 | 0.0542 | 0.033 | 0.0089 |
| 72000.0 | 0.0895 | 0.1794 | 0.065 | 0.0897 | 0.1051 | 0.1003 | 0.0172 |
| 180000.0 | 0.1003 | 0.4357 | 0.1624 | 0.4449 | 0.3834 | 0.2153 | 0.1058 |

## Feature importance

SHAP = exact TreeSHAP (log-odds); permutation = drop in test PR-AUC when the group is shuffled (3 repeats, base 0.414); gain_share = XGBoost total gain share.

| group | mean_abs_shap_random_test | mean_abs_shap_frauds | mean_shap_frauds | perm_pr_auc_drop | perm_pr_auc_drop_std | gain_share |
|---|---|---|---|---|---|---|
| is_transfer | 0.7208 | 1.0989 | 0.6768 | 0.2312 | 0.0022 | 0.0491 |
| log_amount | 0.5896 | 1.5486 | 1.0621 | 0.3394 | 0.0018 | 0.0365 |
| dest_is_new | 0.5888 | 0.4533 | 0.1272 | 0.0345 | 0.0009 | 0.0092 |
| log_dest_n_past | 0.4299 | 0.3211 | 0.1536 | 0.0414 | 0.0006 | 0.0042 |
| log_steps_since_dest_prev | 0.3786 | 1.8123 | -0.1253 | 0.0875 | 0.0011 | 0.2742 |
| hour | 0.3628 | 2.7399 | 2.642 | 0.2552 | 0.0006 | 0.4711 |
| log_amt_to_dest_mean | 0.152 | 0.238 | 0.192 | 0.0168 | 0.0006 | 0.0063 |
| log_dest_mean_amt_past | 0.1378 | 0.3942 | 0.3608 | 0.0403 | 0.0009 | 0.0282 |
| log_dest_amt_sum_24h | 0.0838 | 1.1176 | 1.0091 | 0.0167 | 0.0006 | 0.1176 |
| dest_n_24h | 0.0237 | 0.0219 | 0.005 | 0.0016 | 0.0002 | 0.0036 |

`oracle` = best single score threshold on test (reference only; an upper bound for score-threshold rules, not for the amount-aware rule). Rule choice: a-priori (cost objective, C_a = 18000 assumed); the step-7b test comparison only confirms it post hoc.

Share of the 7 destination-account history features: mean_abs_shap_random_test 51.8%, mean_abs_shap_frauds 44.7%, gain_share 44.3%

## Case studies (final rule)

| cell | pick | step | type | amount | hour | dest_is_new | dest_n_past | dest_n_24h | dest_amt_sum_24h | dest_mean_amt_past | amt_to_dest_mean | steps_since_dest_prev | dest_frauds_before | score | toward fraud | toward legit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TP | highest score | 364 | CASH_OUT | 3116889.41 | 4.0 | 0 | 7.0 | 1 | 226219.0 | 81963.0 | 38.03 | 14.0 | 0 | 1 | hour=4 (+12.20); log_amount=3116889.41$ (+6.20); log_dest_amt_sum_24h=2.26e+05 (+5.64) | log_steps_since_dest_prev=14 (-5.13) |
| TP | median score | 652 | TRANSFER | 258570.41 | 4.0 | 1 | 0.0 | 0 | 0.0 | 258570.0 | 1.0 | 744.0 | 0 | 0.653 | hour=4 (+7.43); log_dest_amt_sum_24h=0 (+5.67); log_dest_n_past=0 (+0.27) | log_steps_since_dest_prev=744 (-5.10); log_amount=258570.41$ (-0.92); dest_is_new=1 (-0.14) |
| FP | highest score | 582 | CASH_OUT | 179449.25 | 6.0 | 0 | 12.0 | 1 | 640702.0 | 184295.0 | 0.97 | 18.0 | 0 | 1 | hour=6 (+14.80); log_steps_since_dest_prev=18 (+4.79); log_dest_amt_sum_24h=6.41e+05 (+3.29) | log_amount=179449.25$ (-1.00); log_amt_to_dest_mean=0.974 (-0.12) |
| FP | median score | 530 | CASH_OUT | 150957.93 | 2.0 | 0 | 31.0 | 0 | 0.0 | 328411.0 | 0.46 | 135.0 | 0 | 0.103 | hour=2 (+6.00); log_dest_amt_sum_24h=0 (+5.72); is_transfer=0 (+0.52) | log_steps_since_dest_prev=135 (-5.78); log_amount=150957.93$ (-1.06); log_dest_n_past=31 (-0.57) |
| FN | lowest score | 362 | CASH_OUT | 174.92 | 2.0 | 0 | 1.0 | 1 | 5580.0 | 5580.0 | 0.03 | 7.0 | 0 | 1.74e-07 | log_dest_amt_sum_24h=5.58e+03 (+5.73); is_transfer=0 (+0.49); log_amt_to_dest_mean=0.0313 (+0.18) | log_steps_since_dest_prev=7 (-12.92); hour=2 (-0.92); dest_is_new=0 (-0.72) |
| FN | median score | 563 | TRANSFER | 633610.66 | 11.0 | 1 | 0.0 | 0 | 0.0 | 633611.0 | 1.0 | 744.0 | 0 | 0.00914 | log_steps_since_dest_prev=744 (+1.02); dest_is_new=1 (+0.60); is_transfer=1 (+0.41) | log_dest_mean_amt_past=6.34e+05 (-0.10); log_amount=633610.66$ (-0.02); dest_n_24h=0 (-0.01) |
| TN | highest score | 601 | CASH_OUT | 79839.4 | 1.0 | 0 | 3.0 | 0 | 0.0 | 132075.0 | 0.6 | 277.0 | 0 | 0.033 | hour=1 (+2.76); log_steps_since_dest_prev=277 (+1.26); is_transfer=0 (+0.51) | log_amount=79839.40$ (-0.55); dest_is_new=0 (-0.37); log_dest_amt_sum_24h=0 (-0.14) |
| TN | median score | 375 | CASH_OUT | 173916.1 | 15.0 | 0 | 6.0 | 1 | 178475.0 | 219337.0 | 0.79 | 22.0 | 0 | 0.000309 | is_transfer=0 (+0.36); hour=15 (+0.07); log_dest_mean_amt_past=2.19e+05 (+0.07) | log_amount=173916.10$ (-0.68); dest_is_new=0 (-0.48); log_dest_n_past=6 (-0.18) |

## The 10 largest-amount false negatives

| step | type | amount | hour | dest_is_new | dest_n_past | dest_n_24h | dest_amt_sum_24h | dest_mean_amt_past | amt_to_dest_mean | steps_since_dest_prev | dest_frauds_before | score | caught by amount-aware rule | toward legit | toward fraud |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 425 | TRANSFER | 10000000.0 | 17.0 | 1 | 0.0 | 0 | 0.0 | 10000000.0 | 1.0 | 744.0 | 0 | 0.0172 | True | is_transfer=1 (-1.11); hour=17 (-0.16); dest_n_24h=0 (-0.01) | log_amount=10000000.00$ (+1.46); log_steps_since_dest_prev=744 (+1.15); log_dest_mean_amt_past=1e+07 (+0.88) |
| 425 | TRANSFER | 10000000.0 | 17.0 | 1 | 0.0 | 0 | 0.0 | 10000000.0 | 1.0 | 744.0 | 0 | 0.0172 | True | is_transfer=1 (-1.11); hour=17 (-0.16); dest_n_24h=0 (-0.01) | log_amount=10000000.00$ (+1.46); log_steps_since_dest_prev=744 (+1.15); log_dest_mean_amt_past=1e+07 (+0.88) |
| 425 | TRANSFER | 10000000.0 | 17.0 | 1 | 0.0 | 0 | 0.0 | 10000000.0 | 1.0 | 744.0 | 0 | 0.0172 | True | is_transfer=1 (-1.11); hour=17 (-0.16); dest_n_24h=0 (-0.01) | log_amount=10000000.00$ (+1.46); log_steps_since_dest_prev=744 (+1.15); log_dest_mean_amt_past=1e+07 (+0.88) |
| 425 | TRANSFER | 10000000.0 | 17.0 | 1 | 0.0 | 0 | 0.0 | 10000000.0 | 1.0 | 744.0 | 0 | 0.0172 | True | is_transfer=1 (-1.11); hour=17 (-0.16); dest_n_24h=0 (-0.01) | log_amount=10000000.00$ (+1.46); log_steps_since_dest_prev=744 (+1.15); log_dest_mean_amt_past=1e+07 (+0.88) |
| 425 | TRANSFER | 10000000.0 | 17.0 | 1 | 0.0 | 0 | 0.0 | 10000000.0 | 1.0 | 744.0 | 0 | 0.0172 | True | is_transfer=1 (-1.11); hour=17 (-0.16); dest_n_24h=0 (-0.01) | log_amount=10000000.00$ (+1.46); log_steps_since_dest_prev=744 (+1.15); log_dest_mean_amt_past=1e+07 (+0.88) |
| 497 | TRANSFER | 10000000.0 | 17.0 | 1 | 0.0 | 0 | 0.0 | 10000000.0 | 1.0 | 744.0 | 0 | 0.0172 | True | is_transfer=1 (-1.11); hour=17 (-0.16); dest_n_24h=0 (-0.01) | log_amount=10000000.00$ (+1.46); log_steps_since_dest_prev=744 (+1.15); log_dest_mean_amt_past=1e+07 (+0.88) |
| 617 | TRANSFER | 10000000.0 | 17.0 | 1 | 0.0 | 0 | 0.0 | 10000000.0 | 1.0 | 744.0 | 0 | 0.0172 | True | is_transfer=1 (-1.11); hour=17 (-0.16); dest_n_24h=0 (-0.01) | log_amount=10000000.00$ (+1.46); log_steps_since_dest_prev=744 (+1.15); log_dest_mean_amt_past=1e+07 (+0.88) |
| 617 | TRANSFER | 10000000.0 | 17.0 | 1 | 0.0 | 0 | 0.0 | 10000000.0 | 1.0 | 744.0 | 0 | 0.0172 | True | is_transfer=1 (-1.11); hour=17 (-0.16); dest_n_24h=0 (-0.01) | log_amount=10000000.00$ (+1.46); log_steps_since_dest_prev=744 (+1.15); log_dest_mean_amt_past=1e+07 (+0.88) |
| 617 | TRANSFER | 10000000.0 | 17.0 | 1 | 0.0 | 0 | 0.0 | 10000000.0 | 1.0 | 744.0 | 0 | 0.0172 | True | is_transfer=1 (-1.11); hour=17 (-0.16); dest_n_24h=0 (-0.01) | log_amount=10000000.00$ (+1.46); log_steps_since_dest_prev=744 (+1.15); log_dest_mean_amt_past=1e+07 (+0.88) |
| 617 | TRANSFER | 10000000.0 | 17.0 | 1 | 0.0 | 0 | 0.0 | 10000000.0 | 1.0 | 744.0 | 0 | 0.0172 | True | is_transfer=1 (-1.11); hour=17 (-0.16); dest_n_24h=0 (-0.01) | log_amount=10000000.00$ (+1.46); log_steps_since_dest_prev=744 (+1.15); log_dest_mean_amt_past=1e+07 (+0.88) |

## Profile of the confusion-matrix cells

| group | n | median score | median amount | share amount >= 1e6 | share TRANSFER | share hour 0-7 | share new destination | median dest_n_24h | share: no earlier fraud to dest |
|---|---|---|---|---|---|---|---|---|---|
| TP | 2605 | 0.653 | 945132.0 | 0.484 | 0.525 | 0.531 | 0.653 | 0.0 | 0.997 |
| FN | 1653 | 0.00914 | 243119.0 | 0.117 | 0.461 | 0.052 | 0.599 | 0.0 | 0.993 |
| FN, 10 largest amount | 10 | 0.0172 | 10000000.0 | 1.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 |
| FP | 5657 | 0.103 | 175238.0 | 0.155 | 0.573 | 0.307 | 0.503 | 0.0 | 0.995 |
| TN (random 20k) | 20000 | 0.000306 | 167579.0 | 0.048 | 0.194 | 0.01 | 0.141 | 0.0 | 0.99 |

## Mean SHAP, FN vs TP (what held the missed frauds back)

| group | mean SHAP TP | mean SHAP FN | FN − TP |
|---|---|---|---|
| hour | 4.18 | 0.219 | -3.961 |
| log_amount | 1.822 | -0.135 | -1.956 |
| log_dest_amt_sum_24h | 1.647 | 0.004 | -1.643 |
| log_steps_since_dest_prev | -0.578 | 0.588 | 1.166 |
| is_transfer | 0.933 | 0.274 | -0.659 |
| log_dest_mean_amt_past | 0.477 | 0.178 | -0.298 |
| log_amt_to_dest_mean | 0.278 | 0.057 | -0.221 |
| log_dest_n_past | 0.189 | 0.098 | -0.09 |
| dest_n_24h | 0.015 | -0.011 | -0.025 |
| dest_is_new | 0.134 | 0.117 | -0.017 |
