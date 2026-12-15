# Threshold rules: paysim

Test: 552,504 rows, 4258 frauds, total fraud amount 6,702,594,765 (= cost of raising no alerts). Cost = missed fraud amount + C_a × alerts, C_a = 18000; savings = 1 − cost / cost(no alerts). All thresholds except `oracle` are fixed on out-of-fold scores only (no test labels or test score distribution); `alert_budget` = the OOF score at the top 0.5%, so its realised test alert rate can differ (column alert_rate_%). `oracle` = lowest test cost with one global score threshold (reference only, not a usable rule); `cost_amount_aware` uses score × amount and can beat it.

## Test results per rule

| model | rule | threshold | alerts | alert_rate_% | tp/fp/fn | precision | recall | f1 | savings |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | f1_pooled | 0.07773 | 1825 | 0.33 | 1093/732/3165 | 0.599 | 0.257 | 0.359 | 0.447 |
| Logistic Regression | f1_fold_median | 0.08573 | 1657 | 0.3 | 1036/621/3222 | 0.625 | 0.243 | 0.35 | 0.427 |
| Logistic Regression | cost_global | 0.01695 | 9694 | 1.755 | 1998/7696/2260 | 0.206 | 0.469 | 0.286 | 0.692 |
| Logistic Regression | cost_amount_aware | 1.037e+04 | 13011 | 2.355 | 1979/11032/2279 | 0.152 | 0.465 | 0.229 | 0.845 |
| Logistic Regression | alert_budget | 0.03359 | 4367 | 0.79 | 1530/2837/2728 | 0.35 | 0.359 | 0.355 | 0.563 |
| Logistic Regression | oracle | 0.005175 | 38525 | 6.973 | 2842/35683/1416 | 0.074 | 0.667 | 0.133 | 0.785 |
| Naive Bayes | f1_pooled | 0.9944 | 5757 | 1.042 | 1235/4522/3023 | 0.215 | 0.29 | 0.247 | 0.627 |
| Naive Bayes | f1_fold_median | 0.9942 | 5793 | 1.048 | 1240/4553/3018 | 0.214 | 0.291 | 0.247 | 0.628 |
| Naive Bayes | cost_global | 0.8598 | 12630 | 2.286 | 1941/10689/2317 | 0.154 | 0.456 | 0.23 | 0.752 |
| Naive Bayes | cost_amount_aware | 5.866e+05 | 9725 | 1.76 | 1466/8259/2792 | 0.151 | 0.344 | 0.21 | 0.812 |
| Naive Bayes | alert_budget | 0.9998 | 2742 | 0.496 | 603/2139/3655 | 0.22 | 0.142 | 0.172 | 0.47 |
| Naive Bayes | oracle | 0.3892 | 25749 | 4.66 | 2572/23177/1686 | 0.1 | 0.604 | 0.171 | 0.801 |
| KNN | f1_pooled | 0.3942 | 1657 | 0.3 | 1126/531/3132 | 0.68 | 0.264 | 0.381 | 0.595 |
| KNN | f1_fold_median | 0.3925 | 1665 | 0.301 | 1128/537/3130 | 0.677 | 0.265 | 0.381 | 0.595 |
| KNN | cost_global | 0.007251 | 4964 | 0.898 | 1729/3235/2529 | 0.348 | 0.406 | 0.375 | 0.716 |
| KNN | cost_amount_aware | 6.242e+04 | 2402 | 0.435 | 1376/1026/2882 | 0.573 | 0.323 | 0.413 | 0.715 |
| KNN | alert_budget | 0.1698 | 3652 | 0.661 | 1550/2102/2708 | 0.424 | 0.364 | 0.392 | 0.697 |
| KNN | oracle | 0.006806 | 4965 | 0.899 | 1730/3235/2528 | 0.348 | 0.406 | 0.375 | 0.716 |
| Decision Tree | f1_pooled | 0.1351 | 4724 | 0.855 | 1962/2762/2296 | 0.415 | 0.461 | 0.437 | 0.793 |
| Decision Tree | f1_fold_median | 0.3125 | 3638 | 0.658 | 1642/1996/2616 | 0.451 | 0.386 | 0.416 | 0.725 |
| Decision Tree | cost_global | 0.1351 | 4724 | 0.855 | 1962/2762/2296 | 0.415 | 0.461 | 0.437 | 0.793 |
| Decision Tree | cost_amount_aware | 4.443e+04 | 5544 | 1.003 | 1943/3601/2315 | 0.35 | 0.456 | 0.396 | 0.874 |
| Decision Tree | alert_budget | 0.15 | 4582 | 0.829 | 1933/2649/2325 | 0.422 | 0.454 | 0.437 | 0.791 |
| Decision Tree | oracle | 0.004376 | 29431 | 5.327 | 3386/26045/872 | 0.115 | 0.795 | 0.201 | 0.884 |
| SVM (RBF) | f1_pooled | -0.9478 | 2247 | 0.407 | 1292/955/2966 | 0.575 | 0.303 | 0.397 | 0.554 |
| SVM (RBF) | f1_fold_median | -0.8995 | 1368 | 0.248 | 940/428/3318 | 0.687 | 0.221 | 0.334 | 0.445 |
| SVM (RBF) | cost_global | -0.9901 | 4041 | 0.731 | 1699/2342/2559 | 0.42 | 0.399 | 0.409 | 0.672 |
| SVM (RBF) | alert_budget | -0.9748 | 3080 | 0.557 | 1524/1556/2734 | 0.495 | 0.358 | 0.415 | 0.626 |
| SVM (RBF) | oracle | -1 | 19219 | 3.479 | 2305/16914/1953 | 0.12 | 0.541 | 0.196 | 0.739 |
| Random Forest | f1_pooled | 0.1338 | 5193 | 0.94 | 2029/3164/2229 | 0.391 | 0.477 | 0.429 | 0.802 |
| Random Forest | f1_fold_median | 0.2848 | 4352 | 0.788 | 1759/2593/2499 | 0.404 | 0.413 | 0.409 | 0.764 |
| Random Forest | cost_global | 0.09783 | 5759 | 1.042 | 2134/3625/2124 | 0.371 | 0.501 | 0.426 | 0.81 |
| Random Forest | cost_amount_aware | 3.56e+04 | 6679 | 1.209 | 2048/4631/2210 | 0.307 | 0.481 | 0.375 | 0.876 |
| Random Forest | alert_budget | 0.1328 | 5214 | 0.944 | 2033/3181/2225 | 0.39 | 0.477 | 0.429 | 0.803 |
| Random Forest | oracle | 0.01346 | 20448 | 3.701 | 2952/17496/1306 | 0.144 | 0.693 | 0.239 | 0.863 |
| AdaBoost | f1_pooled | 0.457 | 2152 | 0.389 | 1465/687/2793 | 0.681 | 0.344 | 0.457 | 0.628 |
| AdaBoost | f1_fold_median | 0.4573 | 2149 | 0.389 | 1462/687/2796 | 0.68 | 0.343 | 0.456 | 0.627 |
| AdaBoost | cost_global | 0.3986 | 9581 | 1.734 | 2604/6977/1654 | 0.272 | 0.612 | 0.376 | 0.886 |
| AdaBoost | cost_amount_aware | 5.176e+05 | 9266 | 1.677 | 1296/7970/2962 | 0.14 | 0.304 | 0.192 | 0.823 |
| AdaBoost | alert_budget | 0.4218 | 4343 | 0.786 | 1928/2415/2330 | 0.444 | 0.453 | 0.448 | 0.736 |
| AdaBoost | oracle | 0.3679 | 21694 | 3.926 | 3372/18322/886 | 0.155 | 0.792 | 0.26 | 0.901 |
| XGBoost | f1_pooled | 0.4345 | 3108 | 0.563 | 1540/1568/2718 | 0.495 | 0.362 | 0.418 | 0.685 |
| XGBoost | f1_fold_median | 0.3834 | 3251 | 0.588 | 1579/1672/2679 | 0.486 | 0.371 | 0.421 | 0.69 |
| XGBoost | cost_global | 0.03303 | 8262 | 1.495 | 2605/5657/1653 | 0.315 | 0.612 | 0.416 | 0.852 |
| XGBoost | cost_amount_aware | 2.642e+04 | 5901 | 1.068 | 2150/3751/2108 | 0.364 | 0.505 | 0.423 | 0.896 |
| XGBoost | alert_budget | 0.06442 | 5621 | 1.017 | 2239/3382/2019 | 0.398 | 0.526 | 0.453 | 0.814 |
| XGBoost | oracle | 0.008889 | 20176 | 3.652 | 3445/16731/813 | 0.171 | 0.809 | 0.282 | 0.918 |
| MLP | f1_pooled | 0.2671 | 3557 | 0.644 | 1717/1840/2541 | 0.483 | 0.403 | 0.439 | 0.721 |
| MLP | f1_fold_median | 0.1887 | 3739 | 0.677 | 1796/1943/2462 | 0.48 | 0.422 | 0.449 | 0.735 |
| MLP | cost_global | 0.03616 | 5532 | 1.001 | 2285/3247/1973 | 0.413 | 0.537 | 0.467 | 0.827 |
| MLP | cost_amount_aware | 1.676e+04 | 5941 | 1.075 | 2187/3754/2071 | 0.368 | 0.514 | 0.429 | 0.897 |
| MLP | alert_budget | 0.05352 | 4838 | 0.876 | 2161/2677/2097 | 0.447 | 0.508 | 0.475 | 0.816 |
| MLP | oracle | 0.004602 | 21797 | 3.945 | 3492/18305/766 | 0.16 | 0.82 | 0.268 | 0.917 |
| Isolation Forest | f1_pooled | 0.6559 | 1159 | 0.21 | 631/528/3627 | 0.544 | 0.148 | 0.233 | 0.308 |
| Isolation Forest | f1_fold_median | 0.652 | 1469 | 0.266 | 758/711/3500 | 0.516 | 0.178 | 0.265 | 0.34 |
| Isolation Forest | cost_global | 0.588 | 10903 | 1.973 | 2049/8854/2209 | 0.188 | 0.481 | 0.27 | 0.706 |
| Isolation Forest | alert_budget | 0.6446 | 1852 | 0.335 | 892/960/3366 | 0.482 | 0.209 | 0.292 | 0.37 |
| Isolation Forest | oracle | 0.5473 | 32054 | 5.802 | 2834/29220/1424 | 0.088 | 0.666 | 0.156 | 0.805 |
| Autoencoder | f1_pooled | 0.1909 | 3622 | 0.656 | 192/3430/4066 | 0.053 | 0.045 | 0.049 | 0.171 |
| Autoencoder | f1_fold_median | 0.03493 | 90899 | 16.452 | 1102/89797/3156 | 0.012 | 0.259 | 0.023 | 0.16 |
| Autoencoder | cost_global | 0.5573 | 331 | 0.06 | 24/307/4234 | 0.073 | 0.006 | 0.01 | 0.012 |
| Autoencoder | alert_budget | 0.4704 | 538 | 0.097 | 40/498/4218 | 0.074 | 0.009 | 0.017 | 0.031 |
| Autoencoder | oracle | 0.08413 | 18221 | 3.298 | 524/17697/3734 | 0.029 | 0.123 | 0.047 | 0.262 |

## Stability: per-fold max-F1 thresholds

| model | per-fold max-F1 thresholds | pooled |
|---|---|---|
| Logistic Regression | 0.0193 / 0.0749 / 0.0857 / 0.0892 / 0.125 | 0.0777 |
| Naive Bayes | 0.987 / 0.994 / 0.995 / 0.994 / 0.992 | 0.994 |
| KNN | 0.15 / 0.439 / 0.392 / 0.313 / 0.398 | 0.394 |
| Decision Tree | 0.212 / 0.478 / 0.312 / 0.0417 / 0.5 | 0.135 |
| SVM (RBF) | -0.923 / -0.935 / -0.87 / -0.477 / -0.9 | -0.948 |
| Random Forest | 0.117 / 0.285 / 0.281 / 0.801 / 0.59 | 0.134 |
| AdaBoost | 0.451 / 0.461 / 0.457 / 0.464 / 0.457 | 0.457 |
| XGBoost | 0.244 / 0.54 / 0.219 / 0.445 / 0.383 | 0.435 |
| MLP | 0.135 / 0.138 / 0.189 / 0.999 / 0.285 | 0.267 |
| Isolation Forest | 0.664 / 0.643 / 0.651 / 0.656 / 0.652 | 0.656 |
| Autoencoder | 0.000183 / 0.0993 / 0.0338 / 0.0349 / 0.054 | 0.191 |

## Cost-rule sensitivity to the review cost C_a

| model | C_a | rule | alerts | recall | precision | savings | oracle_savings |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 3600.0 | cost_global | 62978 | 0.74 | 0.05 | 0.89 | 0.901 |
| Logistic Regression | 18000.0 | cost_global | 9694 | 0.469 | 0.206 | 0.692 | 0.785 |
| Logistic Regression | 90000.0 | cost_global | 4139 | 0.354 | 0.364 | 0.514 | 0.595 |
| Naive Bayes | 3600.0 | cost_global | 31661 | 0.642 | 0.086 | 0.864 | 0.891 |
| Naive Bayes | 18000.0 | cost_global | 12630 | 0.456 | 0.154 | 0.752 | 0.801 |
| Naive Bayes | 90000.0 | cost_global | 3823 | 0.196 | 0.219 | 0.498 | 0.618 |
| KNN | 3600.0 | cost_global | 4976 | 0.406 | 0.348 | 0.727 | 0.727 |
| KNN | 18000.0 | cost_global | 4964 | 0.406 | 0.348 | 0.716 | 0.716 |
| KNN | 90000.0 | cost_global | 2758 | 0.33 | 0.51 | 0.626 | 0.663 |
| Decision Tree | 3600.0 | cost_global | 28516 | 0.788 | 0.118 | 0.943 | 0.948 |
| Decision Tree | 18000.0 | cost_global | 4724 | 0.461 | 0.415 | 0.793 | 0.884 |
| Decision Tree | 90000.0 | cost_global | 4724 | 0.461 | 0.415 | 0.742 | 0.753 |
| SVM (RBF) | 3600.0 | cost_global | 5180 | 0.438 | 0.36 | 0.73 | 0.821 |
| SVM (RBF) | 18000.0 | cost_global | 4041 | 0.399 | 0.42 | 0.672 | 0.739 |
| SVM (RBF) | 90000.0 | cost_global | 2933 | 0.353 | 0.513 | 0.589 | 0.664 |
| Random Forest | 3600.0 | cost_global | 16979 | 0.665 | 0.167 | 0.882 | 0.932 |
| Random Forest | 18000.0 | cost_global | 5759 | 0.501 | 0.371 | 0.81 | 0.863 |
| Random Forest | 90000.0 | cost_global | 5180 | 0.476 | 0.391 | 0.747 | 0.755 |
| AdaBoost | 3600.0 | cost_global | 35203 | 0.825 | 0.1 | 0.949 | 0.957 |
| AdaBoost | 18000.0 | cost_global | 9581 | 0.612 | 0.272 | 0.886 | 0.901 |
| AdaBoost | 90000.0 | cost_global | 2561 | 0.396 | 0.658 | 0.64 | 0.796 |
| XGBoost | 3600.0 | cost_global | 20085 | 0.807 | 0.171 | 0.961 | 0.964 |
| XGBoost | 18000.0 | cost_global | 8262 | 0.612 | 0.315 | 0.852 | 0.918 |
| XGBoost | 90000.0 | cost_global | 4959 | 0.495 | 0.425 | 0.75 | 0.772 |
| MLP | 3600.0 | cost_global | 19975 | 0.804 | 0.171 | 0.957 | 0.966 |
| MLP | 18000.0 | cost_global | 5532 | 0.537 | 0.413 | 0.827 | 0.917 |
| MLP | 90000.0 | cost_global | 3924 | 0.44 | 0.478 | 0.709 | 0.805 |
| Isolation Forest | 3600.0 | cost_global | 59217 | 0.791 | 0.057 | 0.909 | 0.916 |
| Isolation Forest | 18000.0 | cost_global | 10903 | 0.481 | 0.188 | 0.706 | 0.805 |
| Isolation Forest | 90000.0 | cost_global | 3005 | 0.281 | 0.398 | 0.441 | 0.591 |
| Autoencoder | 3600.0 | cost_global | 150973 | 0.341 | 0.01 | 0.362 | 0.709 |
| Autoencoder | 18000.0 | cost_global | 331 | 0.006 | 0.073 | 0.012 | 0.262 |
| Autoencoder | 90000.0 | cost_global | 74 | 0.002 | 0.122 | -0.001 | 0.16 |
