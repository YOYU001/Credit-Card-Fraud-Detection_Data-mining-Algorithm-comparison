# Final model: ulb

XGBoost {'max_depth': 8}, natural class ratio, refit on the whole train period (as step 6). Decision rule: alert if score ≥ 0.2305, the threshold minimising the OOF cost at C_a = 5 (missed fraud = its amount, alert = C_a). Refit vs saved step-6 test scores: max |diff| = 0.0e+00.

Test: PR-AUC 0.778, ROC-AUC 0.978, alerts 77 (0.10%), TP 68, FP 9, FN 29, precision 0.883, recall 0.701, F1 0.782, MCC 0.787, cost 3,339, savings 0.712 (max-F1 rule: F1 0.782, savings 0.712).

## Cost sensitivity (final model)

| C_a | rule | threshold | alerts | alert_rate_% | tp | fp | fn | precision | recall | f1 | cost | savings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | max_f1 | 0.2811 | 77 | 0.105 | 68 | 9 | 29 | 0.883 | 0.701 | 0.782 | 3031.0 | 0.739 |
| 1.0 | cost_global | 0.0008304 | 640 | 0.872 | 80 | 560 | 17 | 0.125 | 0.825 | 0.217 | 2419.0 | 0.791 |
| 1.0 | cost_amount_aware | 0.04435 | 1679 | 2.286 | 69 | 1610 | 28 | 0.041 | 0.711 | 0.078 | 3117.0 | 0.731 |
| 1.0 | oracle | 0.005643 | 181 | 0.246 | 79 | 102 | 18 | 0.436 | 0.814 | 0.568 | 1972.0 | 0.83 |
| 5.0 | max_f1 | 0.2811 | 77 | 0.105 | 68 | 9 | 29 | 0.883 | 0.701 | 0.782 | 3339.0 | 0.712 |
| 5.0 | cost_global | 0.2305 | 77 | 0.105 | 68 | 9 | 29 | 0.883 | 0.701 | 0.782 | 3339.0 | 0.712 |
| 5.0 | cost_amount_aware | 2.567 | 102 | 0.139 | 37 | 65 | 60 | 0.363 | 0.381 | 0.372 | 2615.0 | 0.774 |
| 5.0 | oracle | 0.005643 | 181 | 0.246 | 79 | 102 | 18 | 0.436 | 0.814 | 0.568 | 2696.0 | 0.767 |
| 20.0 | max_f1 | 0.2811 | 77 | 0.105 | 68 | 9 | 29 | 0.883 | 0.701 | 0.782 | 4494.0 | 0.612 |
| 20.0 | cost_global | 0.6035 | 66 | 0.09 | 63 | 3 | 34 | 0.955 | 0.649 | 0.773 | 6295.0 | 0.457 |
| 20.0 | cost_amount_aware | 33.09 | 34 | 0.046 | 26 | 8 | 71 | 0.765 | 0.268 | 0.397 | 3562.0 | 0.693 |
| 20.0 | oracle | 0.1268 | 81 | 0.11 | 71 | 10 | 26 | 0.877 | 0.732 | 0.798 | 4328.0 | 0.627 |
| 50.0 | max_f1 | 0.2811 | 77 | 0.105 | 68 | 9 | 29 | 0.883 | 0.701 | 0.782 | 6804.0 | 0.413 |
| 50.0 | cost_global | 0.6795 | 64 | 0.087 | 61 | 3 | 36 | 0.953 | 0.629 | 0.758 | 8184.0 | 0.294 |
| 50.0 | cost_amount_aware | 58.64 | 25 | 0.034 | 21 | 4 | 76 | 0.84 | 0.216 | 0.344 | 4522.0 | 0.61 |
| 50.0 | oracle | 0.2043 | 79 | 0.108 | 70 | 9 | 27 | 0.886 | 0.722 | 0.795 | 6704.0 | 0.422 |

## Savings by rule, all checked models

| model | C_a | max_f1 | cost_global | cost_amount_aware | oracle |
|---|---|---|---|---|---|
| Logistic Regression | 1.0 | 0.738 | 0.714 | 0.714 | 0.776 |
| Logistic Regression | 5.0 | 0.691 | 0.701 | 0.698 | 0.71 |
| Logistic Regression | 20.0 | 0.515 | 0.511 | 0.604 | 0.575 |
| Logistic Regression | 50.0 | 0.163 | 0.133 | 0.425 | 0.329 |
| MLP | 1.0 | 0.78 | 0.803 | 0.704 | 0.872 |
| MLP | 5.0 | 0.753 | 0.724 | 0.839 | 0.753 |
| MLP | 20.0 | 0.653 | 0.641 | 0.626 | 0.653 |
| MLP | 50.0 | 0.454 | 0.419 | 0.484 | 0.472 |
| Random Forest | 1.0 | 0.732 | 0.77 | 0.773 | 0.78 |
| Random Forest | 5.0 | 0.704 | 0.75 | 0.731 | 0.75 |
| Random Forest | 20.0 | 0.602 | 0.609 | 0.647 | 0.639 |
| Random Forest | 50.0 | 0.398 | 0.415 | 0.522 | 0.428 |
| XGBoost | 1.0 | 0.739 | 0.791 | 0.731 | 0.83 |
| XGBoost | 5.0 | 0.712 | 0.712 | 0.774 | 0.767 |
| XGBoost | 20.0 | 0.612 | 0.457 | 0.693 | 0.627 |
| XGBoost | 50.0 | 0.413 | 0.294 | 0.61 | 0.422 |

Stability checks:

- C_a = 1: cost_global ≥ max-F1 savings for 3/4 models; amount-aware ≥ cost_global for 2/4; ranking by cost_global savings: MLP > XGBoost > Random Forest > Logistic Regression; cost_global gap to test oracle: Logistic Regression 0.062, MLP 0.069, Random Forest 0.009, XGBoost 0.039
- C_a = 5: cost_global ≥ max-F1 savings for 3/4 models; amount-aware ≥ cost_global for 2/4; ranking by cost_global savings: Random Forest > MLP > XGBoost > Logistic Regression; cost_global gap to test oracle: Logistic Regression 0.009, MLP 0.029, Random Forest 0.000, XGBoost 0.055
- C_a = 20: cost_global ≥ max-F1 savings for 1/4 models; amount-aware ≥ cost_global for 3/4; ranking by cost_global savings: MLP > Random Forest > Logistic Regression > XGBoost; cost_global gap to test oracle: Logistic Regression 0.064, MLP 0.012, Random Forest 0.029, XGBoost 0.170
- C_a = 50: cost_global ≥ max-F1 savings for 1/4 models; amount-aware ≥ cost_global for 4/4; ranking by cost_global savings: MLP > Random Forest > XGBoost > Logistic Regression; cost_global gap to test oracle: Logistic Regression 0.196, MLP 0.053, Random Forest 0.013, XGBoost 0.128

## Drift of the cost-optimal threshold (final model)

Per-fold OOF cost-optimal thresholds, the pooled OOF threshold used, and the test-optimal one:

| C_a | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | pooled OOF (used) | test oracle |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.1975 | 0.019 | 0.9254 | 0.0015 | 0.0002 | 0.0008 | 0.0056 |
| 5.0 | 0.4099 | 0.019 | 0.9746 | 0.0015 | 0.9109 | 0.2305 | 0.0056 |
| 20.0 | 0.4099 | 0.019 | 0.9746 | 0.6035 | 0.9109 | 0.6035 | 0.1268 |
| 50.0 | 0.6795 | 0.6942 | 0.9746 | 0.9987 | 0.9109 | 0.6795 | 0.2043 |

## Feature importance

SHAP = exact TreeSHAP (log-odds); permutation = drop in test PR-AUC when the group is shuffled (3 repeats, base 0.778); gain_share = XGBoost total gain share.

| group | mean_abs_shap_random_test | mean_abs_shap_frauds | mean_shap_frauds | perm_pr_auc_drop | perm_pr_auc_drop_std | gain_share |
|---|---|---|---|---|---|---|
| V4 | 1.3866 | 1.3398 | 1.044 | 0.055 | 0.0063 | 0.0106 |
| V14 | 0.7736 | 5.9576 | 5.8372 | 0.4699 | 0.0144 | 0.7665 |
| V12 | 0.6624 | 0.9136 | 0.6783 | 0.0243 | 0.002 | 0.0091 |
| log_amount | 0.4387 | 0.5382 | -0.0381 | 0.003 | 0.003 | 0.0066 |
| V10 | 0.4137 | 0.9607 | 0.7526 | 0.0057 | 0.0018 | 0.0078 |
| V8 | 0.4115 | 1.0449 | -0.5291 | -0.0008 | 0.0027 | 0.0093 |
| V11 | 0.3509 | 0.2416 | 0.1202 | 0.0075 | 0.0034 | 0.0026 |
| hour | 0.327 | 0.317 | 0.3069 | -0.0032 | 0.0005 | 0.0081 |
| V19 | 0.266 | 0.2091 | 0.0078 | 0.0008 | 0.0014 | 0.0031 |
| V1 | 0.2403 | 0.3111 | -0.0412 | -0.001 | 0.0004 | 0.0027 |
| V7 | 0.2357 | 1.8141 | 1.3126 | 0.2451 | 0.0183 | 0.1024 |
| V26 | 0.2189 | 0.2611 | 0.0845 | -0.0017 | 0.001 | 0.005 |
| V24 | 0.2185 | 0.2645 | 0.1141 | 0.0007 | 0.0007 | 0.0021 |
| V22 | 0.212 | 0.2538 | -0.0418 | 0.0009 | 0.0019 | 0.0036 |
| V6 | 0.1955 | 0.1367 | -0.0625 | 0.0005 | 0.001 | 0.002 |
| V21 | 0.1939 | 0.1743 | 0.0306 | 0.0024 | 0.0058 | 0.0051 |
| V25 | 0.188 | 0.2655 | -0.1866 | -0.0044 | 0.001 | 0.0029 |
| V28 | 0.1862 | 0.5219 | -0.1513 | -0.0018 | 0.0006 | 0.0057 |
| V16 | 0.1833 | 0.3433 | 0.252 | 0.0098 | 0.0018 | 0.0031 |
| V2 | 0.1792 | 0.2612 | -0.1698 | -0.0024 | 0.0025 | 0.0044 |

`oracle` = best single score threshold on test (reference only; an upper bound for score-threshold rules, not for the amount-aware rule). Rule choice: a-priori (cost objective, C_a = 5 assumed); the step-7b test comparison only confirms it post hoc.

## Case studies (final rule)

| cell | pick | time_s | amount | hour | score | toward fraud | toward legit |
|---|---|---|---|---|---|---|---|
| TP | highest score | 167338.0 | 349.08 | 22.5 | 1 | V14=-4.7 (+8.33); V7=-0.922 (+2.20); V10=-4.39 (+2.04) | V20=0.65 (-0.47); V25=0.103 (-0.39); V2=2.79 (-0.36) |
| TP | median score | 148476.0 | 0.76 | 17.2 | 0.999 | V14=-6.8 (+8.27); V7=-2.65 (+2.71); V4=4.02 (+1.68) | V8=1.13 (-1.58); V28=0.676 (-1.45); V27=0.719 (-0.76) |
| FP | highest score | 168575.0 | 13.91 | 22.8 | 0.975 | V14=-3.98 (+8.93); V7=-1.15 (+2.74); V4=3.81 (+1.75) | V18=1.52 (-0.64); log_amount=13.91$ (-0.59); V5=3.9 (-0.55) |
| FP | median score | 166198.0 | 25691.16 | 22.2 | 0.421 | V14=-6.8 (+4.54); V12=-9.19 (+1.51); V4=15.3 (+1.31) | V7=121 (-1.85); V2=-31.9 (-0.80); V27=31.6 (-0.57) |
| FN | lowest score | 141565.0 | 4.49 | 15.3 | 3.93e-06 | V6=-0.478 (+0.29); V28=0.0108 (+0.23); V1=0.115 (+0.22) | V4=0.117 (-1.44); V12=0.282 (-1.02); V21=-0.284 (-0.54) |
| FN | median score | 152802.0 | 357.95 | 18.4 | 0.000313 | log_amount=357.95$ (+1.43); V14=-2.33 (+1.38); hour=18.4 (+0.61) | V12=0.483 (-1.14); V18=0.892 (-0.83); V15=0.821 (-0.47) |
| TN | highest score | 162332.0 | 0.77 | 21.1 | 0.167 | V14=-7.65 (+5.05); V10=-2.45 (+1.51); V4=3.43 (+1.20) | V7=2.16 (-2.05); V21=-0.259 (-0.52); V27=-0.512 (-0.45) |
| TN | median score | 142922.0 | 73.0 | 15.7 | 2.97e-06 | V4=1.72 (+0.49); V13=-1.76 (+0.30); V15=-1.27 (+0.24) | V12=0.714 (-1.27); V14=-0.162 (-1.00); V8=0.399 (-0.67) |

## The 10 largest-amount false negatives

| time_s | amount | hour | score | caught by amount-aware rule | toward legit | toward fraud |
|---|---|---|---|---|---|---|
| 154309.0 | 1096.99 | 18.9 | 3.61e-05 | False | V14=0.985 (-1.15); V12=0.98 (-1.07); V4=0.163 (-1.06) | log_amount=1096.99$ (+0.73); V26=-1.13 (+0.59); hour=18.9 (+0.50) |
| 166831.0 | 634.3 | 22.3 | 0.00564 | True | V10=1.33 (-0.70); V14=0.334 (-0.60); V21=-0.315 (-0.42) | log_amount=634.30$ (+1.51); V2=-1.13 (+0.71); V8=-1.16 (+0.71) |
| 152802.0 | 357.95 | 18.4 | 0.000313 | False | V12=0.483 (-1.14); V18=0.892 (-0.83); V15=0.821 (-0.47) | log_amount=357.95$ (+1.43); V14=-2.33 (+1.38); hour=18.4 (+0.61) |
| 150139.0 | 237.26 | 17.7 | 0.00896 | False | V8=0.433 (-0.74); V2=-2.71 (-0.51); V1=-6.68 (-0.49) | V17=-4.45 (+1.63); V10=-2.8 (+1.36); V12=-2.56 (+0.73) |
| 141320.0 | 195.66 | 15.3 | 0.204 | True | V8=2.24 (-1.52); V27=0.911 (-0.68); V1=-6.35 (-0.50) | V17=-7.93 (+1.63); V12=-4.13 (+1.18); V4=2.34 (+1.15) |
| 156685.0 | 187.11 | 19.5 | 0.000213 | False | V4=-0.458 (-1.18); V12=0.501 (-1.12); V11=-0.8 (-0.43) | V14=-1.82 (+0.88); hour=19.5 (+0.62); V10=-1.61 (+0.50) |
| 159844.0 | 45.51 | 20.4 | 0.127 | True | V7=-0.44 (-1.85); V8=0.592 (-1.11); log_amount=45.51$ (-0.66) | V14=-6.07 (+5.63); V4=5.8 (+1.64); V10=-2.22 (+1.32) |
| 170348.0 | 42.53 | 23.3 | 3.13e-05 | False | V12=0.729 (-0.85); log_amount=42.53$ (-0.74); V4=0.409 (-0.65) | V14=-1.95 (+1.01); V28=-0.0153 (+0.40); V8=-0.0684 (+0.19) |
| 166028.0 | 39.9 | 22.1 | 0.00769 | False | V8=0.278 (-1.36); V28=0.443 (-0.94); V27=0.684 (-0.57) | V17=-1.73 (+1.66); V14=-3.57 (+1.41); V10=-2.52 (+1.05) |
| 139107.0 | 22.47 | 14.6 | 0.000617 | False | V10=4.03 (-0.72); V1=-4.67 (-0.56); V5=5.23 (-0.52) | V4=5.15 (+1.42); V8=-0.705 (+0.70); V20=-2.29 (+0.61) |

## Profile of the confusion-matrix cells

| group | n | median score | median amount | share amount > 500 | median hour |
|---|---|---|---|---|---|
| TP | 68 | 0.998 | 2.95 | 0.088 | 18.2 |
| FN | 29 | 0.000313 | 7.59 | 0.069 | 18.8 |
| FN, 10 largest amount | 10 | 0.00313 | 191.38 | 0.2 | 19.2 |
| FP | 9 | 0.421 | 2.0 | 0.111 | 21.3 |
| TN (random 20k) | 20000 | 2.96e-06 | 19.95 | 0.031 | 18.7 |

## Mean SHAP, FN vs TP (what held the missed frauds back)

| group | mean SHAP TP | mean SHAP FN | FN − TP |
|---|---|---|---|
| V14 | 7.712 | 1.442 | -6.27 |
| V7 | 2.081 | -0.489 | -2.57 |
| V12 | 1.053 | -0.201 | -1.254 |
| V10 | 1.109 | -0.083 | -1.191 |
| V4 | 1.324 | 0.388 | -0.936 |
| V8 | -0.79 | 0.082 | 0.872 |
| V17 | 0.865 | 0.262 | -0.603 |
| V16 | 0.366 | -0.016 | -0.383 |
| V11 | 0.23 | -0.138 | -0.368 |
| V3 | 0.241 | -0.059 | -0.3 |
| V18 | 0.03 | -0.205 | -0.235 |
| V28 | -0.219 | 0.007 | 0.226 |
