# Final model: sparkov

XGBoost {'max_depth': 8}, natural class ratio, refit on the whole train period (as step 6). Decision rule: alert if score ≥ 0.0031, the threshold minimising the OOF cost at C_a = 5 (missed fraud = its amount, alert = C_a). Refit vs saved step-6 test scores: max |diff| = 0.0e+00.

Test: PR-AUC 0.968, ROC-AUC 0.999, alerts 3,749 (0.67%), TP 2098, FP 1651, FN 47, precision 0.560, recall 0.978, F1 0.712, MCC 0.739, cost 28,447, savings 0.975 (max-F1 rule: F1 0.922, savings 0.948).

## Cost sensitivity (final model)

| C_a | rule | threshold | alerts | alert_rate_% | tp | fp | fn | precision | recall | f1 | cost | savings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | max_f1 | 0.2254 | 2112 | 0.38 | 1962 | 150 | 183 | 0.929 | 0.915 | 0.922 | 50820.0 | 0.955 |
| 1.0 | cost_global | 0.0007693 | 5882 | 1.058 | 2120 | 3762 | 25 | 0.36 | 0.988 | 0.528 | 10433.0 | 0.991 |
| 1.0 | cost_amount_aware | 0.06535 | 5989 | 1.078 | 2109 | 3880 | 36 | 0.352 | 0.983 | 0.519 | 7019.0 | 0.994 |
| 1.0 | oracle | 0.0005835 | 6600 | 1.188 | 2126 | 4474 | 19 | 0.322 | 0.991 | 0.486 | 8968.0 | 0.992 |
| 5.0 | max_f1 | 0.2254 | 2112 | 0.38 | 1962 | 150 | 183 | 0.929 | 0.915 | 0.922 | 59268.0 | 0.948 |
| 5.0 | cost_global | 0.003133 | 3749 | 0.675 | 2098 | 1651 | 47 | 0.56 | 0.978 | 0.712 | 28447.0 | 0.975 |
| 5.0 | cost_amount_aware | 0.7238 | 3303 | 0.594 | 2066 | 1237 | 79 | 0.625 | 0.963 | 0.758 | 23605.0 | 0.979 |
| 5.0 | oracle | 0.01188 | 2811 | 0.506 | 2071 | 740 | 74 | 0.737 | 0.966 | 0.836 | 27972.0 | 0.975 |
| 20.0 | max_f1 | 0.2254 | 2112 | 0.38 | 1962 | 150 | 183 | 0.929 | 0.915 | 0.922 | 90948.0 | 0.92 |
| 20.0 | cost_global | 0.01735 | 2655 | 0.478 | 2061 | 594 | 84 | 0.776 | 0.961 | 0.859 | 69714.0 | 0.938 |
| 20.0 | cost_amount_aware | 4.588 | 2518 | 0.453 | 1997 | 521 | 148 | 0.793 | 0.931 | 0.857 | 66616.0 | 0.941 |
| 20.0 | oracle | 0.01803 | 2636 | 0.474 | 2061 | 575 | 84 | 0.782 | 0.961 | 0.862 | 69334.0 | 0.939 |
| 50.0 | max_f1 | 0.2254 | 2112 | 0.38 | 1962 | 150 | 183 | 0.929 | 0.915 | 0.922 | 154308.0 | 0.864 |
| 50.0 | cost_global | 0.07816 | 2253 | 0.405 | 2004 | 249 | 141 | 0.889 | 0.934 | 0.911 | 148969.0 | 0.869 |
| 50.0 | cost_amount_aware | 24.93 | 1847 | 0.332 | 1621 | 226 | 524 | 0.878 | 0.756 | 0.812 | 127278.0 | 0.888 |
| 50.0 | oracle | 0.06073 | 2300 | 0.414 | 2014 | 286 | 131 | 0.876 | 0.939 | 0.906 | 146413.0 | 0.871 |

## Savings by rule, all checked models

| model | C_a | max_f1 | cost_global | cost_amount_aware | oracle |
|---|---|---|---|---|---|
| Logistic Regression | 1.0 | 0.74 | 0.933 | 0.961 | 0.935 |
| Logistic Regression | 5.0 | 0.734 | 0.872 | 0.919 | 0.876 |
| Logistic Regression | 20.0 | 0.712 | 0.795 | 0.841 | 0.798 |
| Logistic Regression | 50.0 | 0.667 | 0.704 | 0.732 | 0.707 |
| MLP | 1.0 | 0.937 | 0.99 | 0.993 | 0.991 |
| MLP | 5.0 | 0.93 | 0.974 | 0.978 | 0.976 |
| MLP | 20.0 | 0.903 | 0.934 | 0.946 | 0.935 |
| MLP | 50.0 | 0.85 | 0.868 | 0.89 | 0.869 |
| Random Forest | 1.0 | 0.948 | 0.992 | 0.991 | 0.992 |
| Random Forest | 5.0 | 0.941 | 0.976 | 0.973 | 0.977 |
| Random Forest | 20.0 | 0.915 | 0.938 | 0.938 | 0.938 |
| Random Forest | 50.0 | 0.864 | 0.873 | 0.884 | 0.874 |
| XGBoost | 1.0 | 0.955 | 0.991 | 0.994 | 0.992 |
| XGBoost | 5.0 | 0.948 | 0.975 | 0.979 | 0.975 |
| XGBoost | 20.0 | 0.92 | 0.938 | 0.941 | 0.939 |
| XGBoost | 50.0 | 0.864 | 0.869 | 0.888 | 0.871 |

Stability checks:

- C_a = 1: cost_global ≥ max-F1 savings for 4/4 models; amount-aware ≥ cost_global for 3/4; ranking by cost_global savings: Random Forest > XGBoost > MLP > Logistic Regression; cost_global gap to test oracle: Logistic Regression 0.002, MLP 0.001, Random Forest 0.000, XGBoost 0.001
- C_a = 5: cost_global ≥ max-F1 savings for 4/4 models; amount-aware ≥ cost_global for 3/4; ranking by cost_global savings: Random Forest > XGBoost > MLP > Logistic Regression; cost_global gap to test oracle: Logistic Regression 0.004, MLP 0.003, Random Forest 0.001, XGBoost 0.000
- C_a = 20: cost_global ≥ max-F1 savings for 4/4 models; amount-aware ≥ cost_global for 3/4; ranking by cost_global savings: XGBoost > Random Forest > MLP > Logistic Regression; cost_global gap to test oracle: Logistic Regression 0.003, MLP 0.001, Random Forest 0.000, XGBoost 0.000
- C_a = 50: cost_global ≥ max-F1 savings for 4/4 models; amount-aware ≥ cost_global for 4/4; ranking by cost_global savings: Random Forest > XGBoost > MLP > Logistic Regression; cost_global gap to test oracle: Logistic Regression 0.002, MLP 0.001, Random Forest 0.001, XGBoost 0.002

## Drift of the cost-optimal threshold (final model)

Per-fold OOF cost-optimal thresholds, the pooled OOF threshold used, and the test-optimal one:

| C_a | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | pooled OOF (used) | test oracle |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.0004 | 0.0008 | 0.0021 | 0.0014 | 0.0045 | 0.0008 | 0.0006 |
| 5.0 | 0.0046 | 0.0052 | 0.0033 | 0.0025 | 0.0102 | 0.0031 | 0.0119 |
| 20.0 | 0.0177 | 0.0187 | 0.0174 | 0.0072 | 0.0549 | 0.0174 | 0.018 |
| 50.0 | 0.0402 | 0.0681 | 0.0315 | 0.0401 | 0.0924 | 0.0782 | 0.0607 |

## Feature importance

SHAP = exact TreeSHAP (log-odds); permutation = drop in test PR-AUC when the group is shuffled (3 repeats, base 0.968); gain_share = XGBoost total gain share.

| group | mean_abs_shap_random_test | mean_abs_shap_frauds | mean_shap_frauds | perm_pr_auc_drop | perm_pr_auc_drop_std | gain_share |
|---|---|---|---|---|---|---|
| log_amt | 2.153 | 6.5991 | 6.5496 | 0.907 | 0.001 | 0.3497 |
| amt_sum_24h | 1.263 | 3.7538 | 3.2323 | 0.2204 | 0.0066 | 0.2976 |
| hour | 1.1369 | 1.7781 | 1.5245 | 0.194 | 0.0012 | 0.0628 |
| category | 1.0055 | 2.3818 | 1.8146 | 0.5395 | 0.003 | 0.1788 |
| amt_to_card_mean | 0.6917 | 0.6767 | 0.286 | 0.0248 | 0.0008 | 0.0121 |
| log_secs_since_prev | 0.4681 | 0.6346 | 0.3048 | 0.0243 | 0.0007 | 0.0098 |
| n_txn_24h | 0.4567 | 0.6284 | -0.1576 | 0.0325 | 0.0009 | 0.0336 |
| n_txn_7d | 0.4063 | 0.8163 | 0.3521 | 0.0167 | 0.0014 | 0.0236 |
| age | 0.376 | 0.5267 | 0.1364 | 0.0461 | 0.0027 | 0.0106 |
| log_city_pop | 0.3541 | 0.5001 | -0.1504 | 0.0063 | 0.001 | 0.0066 |
| card_mean_amt_past | 0.2741 | 0.3957 | 0.0715 | 0.0024 | 0.0002 | 0.0079 |
| distance_km | 0.1544 | 0.1788 | -0.0623 | 0.0002 | 0.0001 | 0.0022 |
| day_of_week | 0.1482 | 0.2386 | -0.0019 | 0.0007 | 0.0003 | 0.0018 |
| gender_male | 0.1185 | 0.3147 | 0.0902 | 0.0044 | 0.0001 | 0.0014 |
| n_txn_1h | 0.0302 | 0.2025 | 0.1359 | 0.0007 | 0.0001 | 0.0015 |
| is_first_txn | 0.0015 | 0.0026 | 0.0017 | 0.0001 | 0.0 | 0.0 |

`oracle` = best single score threshold on test (reference only; an upper bound for score-threshold rules, not for the amount-aware rule). Rule choice: a-priori (cost objective, C_a = 5 assumed); the step-7b test comparison only confirms it post hoc.

Share of the 8 per-card history features: mean_abs_shap_random_test 39.7%, mean_abs_shap_frauds 36.2%, gain_share 38.6%

## Case studies (final rule)

| cell | pick | time | amt | category | hour | day_of_week | age | distance_km | is_first_txn | mins_since_prev | n_txn_1h | n_txn_24h | n_txn_7d | amt_sum_24h | card_mean_amt_past | amt_to_card_mean | card_frauds_before | score | toward fraud | toward legit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TP | highest score | 2020-06-24 02:56:50 | 287.38 | grocery_pos | 2.9 | 2 | 61.0 | 71.0 | 0 | 132.4 | 0.0 | 2.0 | 2.0 | 595.0 | 297.6 | 0.97 | 2 | 1 | category=grocery_pos (+8.07); log_amt=287.38$ (+7.56); card_mean_amt_past=298 (+3.92) | amt_to_card_mean=0.966 (-1.39); age=61.2 (-0.29); log_secs_since_prev=132min (-0.12) |
| TP | median score | 2020-08-24 03:07:19 | 302.55 | grocery_pos | 3.1 | 0 | 75.0 | 90.0 | 0 | 161.0 | 0.0 | 4.0 | 29.0 | 439.0 | 62.7 | 4.83 | 1 | 1 | category=grocery_pos (+7.97); log_amt=302.55$ (+7.53); hour=3.12 (+0.90) | age=74.8 (-1.23); log_secs_since_prev=161min (-0.37); gender_male=0 (-0.37) |
| FP | highest score | 2020-07-08 01:53:49 | 774.23 | misc_net | 1.9 | 2 | 30.0 | 74.0 | 0 | 69.1 | 0.0 | 4.0 | 18.0 | 766.0 | 68.7 | 11.27 | 12 | 0.999 | log_amt=774.23$ (+7.95); hour=1.88 (+2.77); amt_to_card_mean=11.3 (+1.77) | category=misc_net (-0.70); card_mean_amt_past=68.7 (-0.29); n_txn_1h=0 (-0.04) |
| FP | median score | 2020-09-30 00:13:29 | 6.48 | misc_pos | 0.2 | 2 | 45.0 | 51.0 | 0 | 44.5 | 2.0 | 14.0 | 32.0 | 1521.0 | 90.0 | 0.07 | 8 | 0.00995 | amt_sum_24h=1.52e+03 (+1.61); hour=0.217 (+1.09); amt_to_card_mean=0.072 (+1.05) | n_txn_24h=14 (-1.84); n_txn_7d=32 (-0.69); log_city_pop=8.31 (-0.43) |
| FN | lowest score | 2020-07-27 21:20:53 | 5.26 | travel | 21.3 | 0 | 65.0 | 76.0 | 0 | 1660.5 | 0.0 | 0.0 | 25.0 | 0.0 | 57.6 | 0.09 | 0 | 2.54e-06 | log_secs_since_prev=1660min (+0.66); card_mean_amt_past=57.6 (+0.29); gender_male=1 (+0.12) | log_amt=5.26$ (-2.00); category=travel (-1.89); amt_sum_24h=0 (-1.27) |
| FN | median score | 2020-08-14 15:35:43 | 21.42 | health_fitness | 15.6 | 4 | 33.0 | 105.0 | 0 | 2347.5 | 0.0 | 0.0 | 22.0 | 0.0 | 81.5 | 0.26 | 1 | 0.000682 | log_amt=21.42$ (+1.35); log_secs_since_prev=2347min (+0.58); amt_to_card_mean=0.263 (+0.52) | hour=15.6 (-1.34); amt_sum_24h=0 (-1.23); log_city_pop=11.5 (-0.45) |
| TN | highest score | 2020-12-20 01:52:07 | 8.04 | misc_pos | 1.9 | 6 | 35.0 | 104.0 | 0 | 241.2 | 0.0 | 3.0 | 17.0 | 92.0 | 93.5 | 0.09 | 6 | 0.00313 | hour=1.87 (+1.39); log_amt=8.04$ (+1.12); age=35 (+0.75) | amt_sum_24h=92.1 (-1.11); log_secs_since_prev=241min (-0.50); day_of_week=6 (-0.40) |
| TN | median score | 2020-11-08 08:40:58 | 65.1 | gas_transport | 8.7 | 6 | 47.0 | 78.0 | 0 | 2993.4 | 0.0 | 0.0 | 12.0 | 0.0 | 53.3 | 1.22 | 7 | 7.48e-07 | category=gas_transport (+0.24); log_city_pop=6.46 (+0.18); log_secs_since_prev=2993min (+0.08) | log_amt=65.10$ (-3.71); amt_sum_24h=0 (-1.55); amt_to_card_mean=1.22 (-1.25) |

## The 10 largest-amount false negatives

| time | amt | category | hour | day_of_week | age | distance_km | is_first_txn | mins_since_prev | n_txn_1h | n_txn_24h | n_txn_7d | amt_sum_24h | card_mean_amt_past | amt_to_card_mean | card_frauds_before | score | caught by amount-aware rule | toward legit | toward fraud |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2020-08-23 07:00:23 | 1054.16 | shopping_net | 7.0 | 6 | 50.0 | 97.0 | 0 | 434.0 | 0.0 | 1.0 | 39.0 | 120.0 | 89.7 | 11.75 | 1 | 0.000205 | False | amt_sum_24h=120 (-2.97); hour=7 (-1.67); age=49.9 (-1.59) | log_amt=1054.16$ (+4.82); amt_to_card_mean=11.8 (+1.88); n_txn_24h=1 (+0.44) |
| 2020-09-29 11:46:27 | 1029.47 | shopping_pos | 11.8 | 1 | 32.0 | 108.0 | 0 | 1049.0 | 0.0 | 2.0 | 29.0 | 88.0 | 88.9 | 11.58 | 0 | 0.00132 | True | amt_sum_24h=87.5 (-2.90); hour=11.8 (-1.55); log_city_pop=10.5 (-0.67) | log_amt=1029.47$ (+4.83); amt_to_card_mean=11.6 (+1.06); n_txn_24h=2 (+0.31) |
| 2020-08-12 03:35:53 | 913.68 | shopping_net | 3.6 | 2 | 50.0 | 41.0 | 0 | 488.4 | 0.0 | 2.0 | 33.0 | 60.0 | 55.9 | 16.36 | 0 | 0.000726 | False | amt_sum_24h=59.9 (-3.39); age=49.9 (-1.82); log_secs_since_prev=488min (-0.54) | log_amt=913.68$ (+4.63); amt_to_card_mean=16.4 (+1.53); n_txn_24h=2 (+0.31) |
| 2020-09-20 09:22:52 | 879.72 | misc_net | 9.4 | 6 | 32.0 | 83.0 | 0 | 2436.8 | 0.0 | 0.0 | 11.0 | 0.0 | 87.5 | 10.05 | 0 | 0.00191 | True | amt_sum_24h=0 (-2.77); hour=9.37 (-1.37); category=misc_net (-0.69) | log_amt=879.72$ (+5.30); amt_to_card_mean=10.1 (+1.40); age=32.4 (+0.26) |
| 2020-10-04 00:52:01 | 776.66 | misc_net | 0.9 | 6 | 43.0 | 93.0 | 0 | 189.8 | 0.0 | 3.0 | 29.0 | 133.0 | 86.8 | 8.94 | 0 | 0.00218 | True | amt_sum_24h=133 (-3.28); category=misc_net (-1.78); log_secs_since_prev=190min (-0.82) | log_amt=776.66$ (+5.72); hour=0.867 (+2.14); amt_to_card_mean=8.94 (+0.31) |
| 2020-07-11 03:22:29 | 629.85 | misc_pos | 3.4 | 5 | 47.0 | 51.0 | 0 | 5.6 | 2.0 | 7.0 | 26.0 | 951.0 | 53.1 | 11.87 | 7 | 0.00059 | False | n_txn_24h=7 (-1.96); category=misc_pos (-1.44); amt_sum_24h=951 (-1.43) | log_amt=629.85$ (+1.78); hour=3.37 (+1.57); log_secs_since_prev=6min (+0.81) |
| 2020-07-13 23:45:32 | 626.99 | shopping_pos | 23.8 | 0 | 33.0 | 112.0 | 0 | 57.4 | 1.0 | 2.0 | 26.0 | 1809.0 | 54.3 | 11.54 | 8 | 0.00116 | True | category=shopping_pos (-1.87); log_city_pop=8.56 (-1.00); age=33.5 (-0.86) | log_amt=626.99$ (+2.12); amt_sum_24h=1.81e+03 (+1.70); hour=23.8 (+1.18) |
| 2020-08-06 01:16:39 | 615.95 | misc_net | 1.3 | 3 | 27.0 | 55.0 | 0 | 62.3 | 0.0 | 2.0 | 17.0 | 830.0 | 53.7 | 11.48 | 1 | 0.00103 | False | category=misc_net (-1.70); log_city_pop=9.6 (-0.79); amt_sum_24h=830 (-0.77) | log_amt=615.95$ (+2.03); hour=1.27 (+0.96); age=27.4 (+0.80) |
| 2020-09-17 01:01:10 | 599.01 | misc_net | 1.0 | 3 | 50.0 | 48.0 | 0 | 72.1 | 0.0 | 5.0 | 43.0 | 170.0 | 55.8 | 10.73 | 0 | 0.000583 | False | category=misc_net (-1.36); amt_sum_24h=170 (-1.00); age=49.9 (-0.99) | log_amt=599.01$ (+1.84); amt_to_card_mean=10.7 (+1.73); card_mean_amt_past=55.8 (+0.35) |
| 2020-09-08 01:51:50 | 586.09 | misc_net | 1.8 | 1 | 27.0 | 83.0 | 0 | 91.6 | 0.0 | 2.0 | 17.0 | 806.0 | 62.0 | 9.45 | 3 | 0.000222 | False | category=misc_net (-2.02); n_txn_24h=2 (-0.87); log_city_pop=9.16 (-0.75) | log_amt=586.09$ (+2.23); age=27.5 (+1.13); hour=1.85 (+0.48) |

## Profile of the confusion-matrix cells

| group | n | median score | median amt | share amt > 500 | median amt_sum_24h | median amt / card mean | share night (22-04h) | median n_txn_24h | share: no earlier fraud on card | share first txn of card | top categories |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TP | 2098 | 1 | 404.0 | 0.489 | 1834.5 | 5.53 | 0.848 | 4.0 | 0.094 | 0.008 | shopping_net 24%, grocery_pos 23%, misc_net 12% |
| FN | 47 | 0.000682 | 47.6 | 0.213 | 170.0 | 0.78 | 0.426 | 2.0 | 0.34 | 0.0 | travel 19%, personal_care 19%, kids_pets 13% |
| FN, 10 largest amount | 10 | 0.00088 | 703.3 | 1.0 | 151.5 | 11.51 | 0.7 | 2.0 | 0.5 | 0.0 | misc_net 50%, shopping_net 20%, shopping_pos 20% |
| FP | 1651 | 0.00995 | 25.7 | 0.254 | 515.0 | 0.42 | 0.626 | 3.0 | 0.137 | 0.0 | misc_pos 13%, personal_care 12%, kids_pets 10% |
| TN (random 20k) | 20000 | 7.38e-07 | 47.2 | 0.008 | 206.0 | 0.67 | 0.233 | 4.0 | 0.122 | 0.0 | gas_transport 10%, grocery_pos 10%, home 9% |

## Mean SHAP, FN vs TP (what held the missed frauds back)

| group | mean SHAP TP | mean SHAP FN | FN − TP |
|---|---|---|---|
| log_amt | 6.673 | 1.028 | -5.645 |
| amt_sum_24h | 3.31 | -0.231 | -3.541 |
| category | 1.86 | -0.224 | -2.084 |
| hour | 1.565 | -0.284 | -1.849 |
| n_txn_7d | 0.367 | -0.295 | -0.662 |
| amt_to_card_mean | 0.294 | -0.058 | -0.352 |
| log_secs_since_prev | 0.312 | -0.004 | -0.315 |
| card_mean_amt_past | 0.077 | -0.179 | -0.256 |
| age | 0.141 | -0.064 | -0.205 |
| n_txn_1h | 0.139 | 0.001 | -0.137 |
| gender_male | 0.093 | -0.028 | -0.121 |
| n_txn_24h | -0.159 | -0.098 | 0.061 |
