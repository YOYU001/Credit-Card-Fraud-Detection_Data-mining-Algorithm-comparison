# Threshold rules: sparkov

Test: 555,719 rows, 2145 frauds, total fraud amount 1,133,325 (= cost of raising no alerts). Cost = missed fraud amount + C_a × alerts, C_a = 5; savings = 1 − cost / cost(no alerts). All thresholds except `oracle` are fixed on out-of-fold scores only (no test labels or test score distribution); `alert_budget` = the OOF score at the top 0.5%, so its realised test alert rate can differ (column alert_rate_%). `oracle` = lowest test cost with one global score threshold (reference only, not a usable rule); `cost_amount_aware` uses score × amount and can beat it.

## Test results per rule

| model | rule | threshold | alerts | alert_rate_% | tp/fp/fn | precision | recall | f1 | savings |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | f1_pooled | 0.2152 | 1686 | 0.303 | 1167/519/978 | 0.692 | 0.544 | 0.609 | 0.734 |
| Logistic Regression | f1_fold_median | 0.2088 | 1713 | 0.308 | 1174/539/971 | 0.685 | 0.547 | 0.609 | 0.738 |
| Logistic Regression | cost_global | 0.02676 | 9491 | 1.708 | 1621/7870/524 | 0.171 | 0.756 | 0.279 | 0.872 |
| Logistic Regression | cost_amount_aware | 5.039 | 9389 | 1.69 | 1595/7794/550 | 0.17 | 0.744 | 0.277 | 0.919 |
| Logistic Regression | alert_budget | 0.1421 | 2111 | 0.38 | 1257/854/888 | 0.595 | 0.586 | 0.591 | 0.773 |
| Logistic Regression | oracle | 0.02348 | 11126 | 2.002 | 1648/9478/497 | 0.148 | 0.768 | 0.248 | 0.876 |
| Naive Bayes | f1_pooled | 1 | 3407 | 0.613 | 1184/2223/961 | 0.348 | 0.552 | 0.427 | 0.733 |
| Naive Bayes | f1_fold_median | 1 | 3407 | 0.613 | 1184/2223/961 | 0.348 | 0.552 | 0.427 | 0.733 |
| Naive Bayes | cost_global | 0.07636 | 15991 | 2.878 | 1669/14322/476 | 0.104 | 0.778 | 0.184 | 0.876 |
| Naive Bayes | cost_amount_aware | 13.78 | 12035 | 2.166 | 1592/10443/553 | 0.132 | 0.742 | 0.225 | 0.901 |
| Naive Bayes | alert_budget | 1 | 3277 | 0.59 | 1146/2131/999 | 0.35 | 0.534 | 0.423 | 0.709 |
| Naive Bayes | oracle | 0.4502 | 9568 | 1.722 | 1565/8003/580 | 0.164 | 0.73 | 0.267 | 0.877 |
| KNN | f1_pooled | 0.2108 | 1818 | 0.327 | 1418/400/727 | 0.78 | 0.661 | 0.716 | 0.83 |
| KNN | f1_fold_median | 0.2115 | 1814 | 0.326 | 1416/398/729 | 0.781 | 0.66 | 0.715 | 0.829 |
| KNN | cost_global | 0.03692 | 6290 | 1.132 | 1871/4419/274 | 0.297 | 0.872 | 0.444 | 0.93 |
| KNN | cost_amount_aware | 8.096 | 3558 | 0.64 | 1578/1980/567 | 0.444 | 0.736 | 0.553 | 0.942 |
| KNN | alert_budget | 0.1756 | 2054 | 0.37 | 1494/560/651 | 0.727 | 0.697 | 0.712 | 0.85 |
| KNN | oracle | 0.03678 | 6383 | 1.149 | 1877/4506/268 | 0.294 | 0.875 | 0.44 | 0.931 |
| Decision Tree | f1_pooled | 0.4545 | 2014 | 0.362 | 1735/279/410 | 0.861 | 0.809 | 0.834 | 0.893 |
| Decision Tree | f1_fold_median | 0.4545 | 2014 | 0.362 | 1735/279/410 | 0.861 | 0.809 | 0.834 | 0.893 |
| Decision Tree | cost_global | 0.05882 | 3596 | 0.647 | 1960/1636/185 | 0.545 | 0.914 | 0.683 | 0.945 |
| Decision Tree | cost_amount_aware | 10.37 | 2834 | 0.51 | 1745/1089/400 | 0.616 | 0.814 | 0.701 | 0.956 |
| Decision Tree | alert_budget | 0.4516 | 2014 | 0.362 | 1735/279/410 | 0.861 | 0.809 | 0.834 | 0.893 |
| Decision Tree | oracle | 0.02778 | 4585 | 0.825 | 1988/2597/157 | 0.434 | 0.927 | 0.591 | 0.952 |
| SVM (RBF) | f1_pooled | -0.4919 | 1782 | 0.321 | 1508/274/637 | 0.846 | 0.703 | 0.768 | 0.85 |
| SVM (RBF) | f1_fold_median | -0.562 | 1986 | 0.357 | 1592/394/553 | 0.802 | 0.742 | 0.771 | 0.878 |
| SVM (RBF) | cost_global | -0.9817 | 6317 | 1.137 | 1948/4369/197 | 0.308 | 0.908 | 0.46 | 0.942 |
| SVM (RBF) | alert_budget | -0.5355 | 1904 | 0.343 | 1561/343/584 | 0.82 | 0.728 | 0.771 | 0.866 |
| SVM (RBF) | oracle | -0.9447 | 5071 | 0.913 | 1924/3147/221 | 0.379 | 0.897 | 0.533 | 0.944 |
| Random Forest | f1_pooled | 0.38 | 1945 | 0.35 | 1848/97/297 | 0.95 | 0.862 | 0.904 | 0.941 |
| Random Forest | f1_fold_median | 0.375 | 1952 | 0.351 | 1851/101/294 | 0.948 | 0.863 | 0.904 | 0.941 |
| Random Forest | cost_global | 0.07 | 3644 | 0.656 | 2063/1581/82 | 0.566 | 0.962 | 0.713 | 0.976 |
| Random Forest | cost_amount_aware | 26.02 | 3164 | 0.569 | 1639/1525/506 | 0.518 | 0.764 | 0.617 | 0.973 |
| Random Forest | alert_budget | 0.35 | 1979 | 0.356 | 1865/114/280 | 0.942 | 0.869 | 0.904 | 0.945 |
| Random Forest | oracle | 0.065 | 3816 | 0.687 | 2067/1749/78 | 0.542 | 0.964 | 0.694 | 0.977 |
| AdaBoost | f1_pooled | 0.4898 | 1997 | 0.359 | 1799/198/346 | 0.901 | 0.839 | 0.869 | 0.9 |
| AdaBoost | f1_fold_median | 0.4914 | 1980 | 0.356 | 1791/189/354 | 0.905 | 0.835 | 0.868 | 0.898 |
| AdaBoost | cost_global | 0.4192 | 4847 | 0.872 | 2059/2788/86 | 0.425 | 0.96 | 0.589 | 0.97 |
| AdaBoost | cost_amount_aware | 129.9 | 9931 | 1.787 | 1573/8358/572 | 0.158 | 0.733 | 0.261 | 0.935 |
| AdaBoost | alert_budget | 0.4886 | 2015 | 0.363 | 1806/209/339 | 0.896 | 0.842 | 0.868 | 0.904 |
| AdaBoost | oracle | 0.4253 | 4295 | 0.773 | 2053/2242/92 | 0.478 | 0.957 | 0.638 | 0.971 |
| XGBoost | f1_pooled | 0.2254 | 2112 | 0.38 | 1962/150/183 | 0.929 | 0.915 | 0.922 | 0.948 |
| XGBoost | f1_fold_median | 0.2503 | 2099 | 0.378 | 1955/144/190 | 0.931 | 0.911 | 0.921 | 0.945 |
| XGBoost | cost_global | 0.003133 | 3749 | 0.675 | 2098/1651/47 | 0.56 | 0.978 | 0.712 | 0.975 |
| XGBoost | cost_amount_aware | 0.7238 | 3303 | 0.594 | 2066/1237/79 | 0.625 | 0.963 | 0.758 | 0.979 |
| XGBoost | alert_budget | 0.347 | 2044 | 0.368 | 1931/113/214 | 0.945 | 0.9 | 0.922 | 0.941 |
| XGBoost | oracle | 0.01188 | 2811 | 0.506 | 2071/740/74 | 0.737 | 0.966 | 0.836 | 0.975 |
| MLP | f1_pooled | 0.5399 | 2025 | 0.364 | 1915/110/230 | 0.946 | 0.893 | 0.918 | 0.93 |
| MLP | f1_fold_median | 0.5213 | 2037 | 0.367 | 1922/115/223 | 0.944 | 0.896 | 0.919 | 0.934 |
| MLP | cost_global | 0.01018 | 4628 | 0.833 | 2097/2531/48 | 0.453 | 0.978 | 0.619 | 0.974 |
| MLP | cost_amount_aware | 2.126 | 3716 | 0.669 | 2068/1648/77 | 0.557 | 0.964 | 0.706 | 0.978 |
| MLP | alert_budget | 0.4922 | 2053 | 0.369 | 1931/122/214 | 0.941 | 0.9 | 0.92 | 0.936 |
| MLP | oracle | 0.01925 | 3783 | 0.681 | 2089/1694/56 | 0.552 | 0.974 | 0.705 | 0.976 |
| Isolation Forest | f1_pooled | 0.5336 | 2627 | 0.473 | 640/1987/1505 | 0.244 | 0.298 | 0.268 | 0.451 |
| Isolation Forest | f1_fold_median | 0.5337 | 2612 | 0.47 | 639/1973/1506 | 0.245 | 0.298 | 0.269 | 0.45 |
| Isolation Forest | cost_global | 0.4815 | 39525 | 7.112 | 1520/38005/625 | 0.038 | 0.709 | 0.073 | 0.738 |
| Isolation Forest | alert_budget | 0.5317 | 2913 | 0.524 | 669/2244/1476 | 0.23 | 0.312 | 0.265 | 0.465 |
| Isolation Forest | oracle | 0.4921 | 23890 | 4.299 | 1372/22518/773 | 0.057 | 0.64 | 0.105 | 0.766 |
| Autoencoder | f1_pooled | 1.013 | 4257 | 0.766 | 1183/3074/962 | 0.278 | 0.552 | 0.37 | 0.68 |
| Autoencoder | f1_fold_median | 0.9992 | 4361 | 0.785 | 1197/3164/948 | 0.274 | 0.558 | 0.368 | 0.687 |
| Autoencoder | cost_global | 0.5236 | 28464 | 5.122 | 1649/26815/496 | 0.058 | 0.769 | 0.108 | 0.783 |
| Autoencoder | alert_budget | 1.323 | 2845 | 0.512 | 857/1988/1288 | 0.301 | 0.4 | 0.343 | 0.479 |
| Autoencoder | oracle | 0.6207 | 14898 | 2.681 | 1564/13334/581 | 0.105 | 0.729 | 0.184 | 0.812 |

## Stability: per-fold max-F1 thresholds

| model | per-fold max-F1 thresholds | pooled |
|---|---|---|
| Logistic Regression | 0.171 / 0.217 / 0.217 / 0.175 / 0.209 | 0.215 |
| Naive Bayes | 1 / 1 / 1 / 1 / 1 | 1 |
| KNN | 0.246 / 0.283 / 0.159 / 0.158 / 0.211 | 0.211 |
| Decision Tree | 0.56 / 0.417 / 0.478 / 0.414 / 0.455 | 0.455 |
| SVM (RBF) | -0.295 / -0.468 / -0.562 / -0.617 / -0.585 | -0.492 |
| Random Forest | 0.43 / 0.35 / 0.355 / 0.375 / 0.38 | 0.38 |
| AdaBoost | 0.49 / 0.497 / 0.491 / 0.491 / 0.483 | 0.49 |
| XGBoost | 0.256 / 0.225 / 0.25 / 0.193 / 0.381 | 0.225 |
| MLP | 0.535 / 0.521 / 0.403 / 0.446 / 0.576 | 0.54 |
| Isolation Forest | 0.534 / 0.534 / 0.545 / 0.53 / 0.516 | 0.534 |
| Autoencoder | 1.12 / 0.904 / 1.41 / 0.858 / 0.999 | 1.01 |

## Cost-rule sensitivity to the review cost C_a

| model | C_a | rule | alerts | recall | precision | savings | oracle_savings |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 1.0 | cost_global | 43248 | 0.85 | 0.042 | 0.933 | 0.935 |
| Logistic Regression | 5.0 | cost_global | 9491 | 0.756 | 0.171 | 0.872 | 0.876 |
| Logistic Regression | 25.0 | cost_global | 3610 | 0.676 | 0.401 | 0.778 | 0.778 |
| Naive Bayes | 1.0 | cost_global | 23016 | 0.811 | 0.076 | 0.942 | 0.942 |
| Naive Bayes | 5.0 | cost_global | 15991 | 0.778 | 0.104 | 0.876 | 0.877 |
| Naive Bayes | 25.0 | cost_global | 6311 | 0.685 | 0.233 | 0.75 | 0.758 |
| KNN | 1.0 | cost_global | 6704 | 0.877 | 0.281 | 0.953 | 0.956 |
| KNN | 5.0 | cost_global | 6290 | 0.872 | 0.297 | 0.93 | 0.931 |
| KNN | 25.0 | cost_global | 3383 | 0.808 | 0.512 | 0.847 | 0.849 |
| Decision Tree | 1.0 | cost_global | 4557 | 0.925 | 0.436 | 0.967 | 0.968 |
| Decision Tree | 5.0 | cost_global | 3596 | 0.914 | 0.545 | 0.945 | 0.952 |
| Decision Tree | 25.0 | cost_global | 2723 | 0.886 | 0.698 | 0.883 | 0.893 |
| SVM (RBF) | 1.0 | cost_global | 11020 | 0.929 | 0.181 | 0.969 | 0.97 |
| SVM (RBF) | 5.0 | cost_global | 6317 | 0.908 | 0.308 | 0.942 | 0.944 |
| SVM (RBF) | 25.0 | cost_global | 3242 | 0.853 | 0.564 | 0.878 | 0.879 |
| Random Forest | 1.0 | cost_global | 5091 | 0.969 | 0.408 | 0.992 | 0.992 |
| Random Forest | 5.0 | cost_global | 3644 | 0.962 | 0.566 | 0.976 | 0.977 |
| Random Forest | 25.0 | cost_global | 2400 | 0.925 | 0.827 | 0.926 | 0.927 |
| AdaBoost | 1.0 | cost_global | 7363 | 0.973 | 0.283 | 0.989 | 0.989 |
| AdaBoost | 5.0 | cost_global | 4847 | 0.96 | 0.425 | 0.97 | 0.971 |
| AdaBoost | 25.0 | cost_global | 3364 | 0.942 | 0.6 | 0.909 | 0.914 |
| XGBoost | 1.0 | cost_global | 5882 | 0.988 | 0.36 | 0.991 | 0.992 |
| XGBoost | 5.0 | cost_global | 3749 | 0.978 | 0.56 | 0.975 | 0.975 |
| XGBoost | 25.0 | cost_global | 2655 | 0.961 | 0.776 | 0.927 | 0.927 |
| MLP | 1.0 | cost_global | 6205 | 0.982 | 0.339 | 0.99 | 0.991 |
| MLP | 5.0 | cost_global | 4628 | 0.978 | 0.453 | 0.974 | 0.976 |
| MLP | 25.0 | cost_global | 2793 | 0.959 | 0.736 | 0.922 | 0.924 |
| Isolation Forest | 1.0 | cost_global | 89709 | 0.819 | 0.02 | 0.877 | 0.884 |
| Isolation Forest | 5.0 | cost_global | 39525 | 0.709 | 0.038 | 0.738 | 0.766 |
| Isolation Forest | 25.0 | cost_global | 13932 | 0.552 | 0.085 | 0.47 | 0.498 |
| Autoencoder | 1.0 | cost_global | 115413 | 0.845 | 0.016 | 0.843 | 0.885 |
| Autoencoder | 5.0 | cost_global | 28464 | 0.769 | 0.058 | 0.783 | 0.812 |
| Autoencoder | 25.0 | cost_global | 8373 | 0.667 | 0.171 | 0.636 | 0.653 |
