# Threshold rules: ulb

Test: 73,434 rows, 97 frauds, total fraud amount 11,596 (= cost of raising no alerts). Cost = missed fraud amount + C_a × alerts, C_a = 5; savings = 1 − cost / cost(no alerts). All thresholds except `oracle` are fixed on out-of-fold scores only (no test labels or test score distribution); `alert_budget` = the OOF score at the top 0.5%, so its realised test alert rate can differ (column alert_rate_%). `oracle` = lowest test cost with one global score threshold (reference only, not a usable rule); `cost_amount_aware` uses score × amount and can beat it.

## Test results per rule

| model | rule | threshold | alerts | alert_rate_% | tp/fp/fn | precision | recall | f1 | savings |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | f1_pooled | 0.04154 | 136 | 0.185 | 77/59/20 | 0.566 | 0.794 | 0.661 | 0.691 |
| Logistic Regression | f1_fold_median | 0.05589 | 118 | 0.161 | 74/44/23 | 0.627 | 0.763 | 0.688 | 0.689 |
| Logistic Regression | cost_global | 0.02828 | 162 | 0.221 | 78/84/19 | 0.481 | 0.804 | 0.602 | 0.701 |
| Logistic Regression | cost_amount_aware | 4.182 | 178 | 0.242 | 32/146/65 | 0.18 | 0.33 | 0.233 | 0.698 |
| Logistic Regression | alert_budget | 0.01126 | 281 | 0.383 | 82/199/15 | 0.292 | 0.845 | 0.434 | 0.672 |
| Logistic Regression | oracle | 0.04001 | 142 | 0.193 | 78/64/19 | 0.549 | 0.804 | 0.653 | 0.71 |
| Naive Bayes | f1_pooled | 1 | 1204 | 1.64 | 71/1133/26 | 0.059 | 0.732 | 0.109 | 0.21 |
| Naive Bayes | f1_fold_median | 1 | 1204 | 1.64 | 71/1133/26 | 0.059 | 0.732 | 0.109 | 0.21 |
| Naive Bayes | cost_global | 1 | 1204 | 1.64 | 71/1133/26 | 0.059 | 0.732 | 0.109 | 0.21 |
| Naive Bayes | cost_amount_aware | 75.86 | 622 | 0.847 | 23/599/74 | 0.037 | 0.237 | 0.064 | 0.487 |
| Naive Bayes | alert_budget | 1 | 1204 | 1.64 | 71/1133/26 | 0.059 | 0.732 | 0.109 | 0.21 |
| Naive Bayes | oracle | 1 | 1229 | 1.674 | 74/1155/23 | 0.06 | 0.763 | 0.112 | 0.23 |
| KNN | f1_pooled | 0.1973 | 89 | 0.121 | 72/17/25 | 0.809 | 0.742 | 0.774 | 0.749 |
| KNN | f1_fold_median | 0.1973 | 89 | 0.121 | 72/17/25 | 0.809 | 0.742 | 0.774 | 0.749 |
| KNN | cost_global | 0.07424 | 123 | 0.167 | 76/47/21 | 0.618 | 0.784 | 0.691 | 0.738 |
| KNN | cost_amount_aware | 22.76 | 56 | 0.076 | 27/29/70 | 0.482 | 0.278 | 0.353 | 0.748 |
| KNN | alert_budget | 0.03774 | 495 | 0.674 | 79/416/18 | 0.16 | 0.814 | 0.267 | 0.624 |
| KNN | oracle | 0.2203 | 88 | 0.12 | 72/16/25 | 0.818 | 0.742 | 0.778 | 0.749 |
| Decision Tree | f1_pooled | 0.15 | 85 | 0.116 | 70/15/27 | 0.824 | 0.722 | 0.769 | 0.697 |
| Decision Tree | f1_fold_median | 0.25 | 85 | 0.116 | 70/15/27 | 0.824 | 0.722 | 0.769 | 0.697 |
| Decision Tree | cost_global | 0.1515 | 85 | 0.116 | 70/15/27 | 0.824 | 0.722 | 0.769 | 0.697 |
| Decision Tree | cost_amount_aware | 1.856 | 57 | 0.078 | 37/20/60 | 0.649 | 0.381 | 0.481 | 0.732 |
| Decision Tree | alert_budget | 0.009845 | 107 | 0.146 | 71/36/26 | 0.664 | 0.732 | 0.696 | 0.713 |
| Decision Tree | oracle | 0.04545 | 99 | 0.135 | 71/28/26 | 0.717 | 0.732 | 0.724 | 0.716 |
| SVM (RBF) | f1_pooled | -0.8336 | 92 | 0.125 | 76/16/21 | 0.826 | 0.784 | 0.804 | 0.751 |
| SVM (RBF) | f1_fold_median | -0.8134 | 86 | 0.117 | 74/12/23 | 0.86 | 0.763 | 0.809 | 0.75 |
| SVM (RBF) | cost_global | -0.8335 | 92 | 0.125 | 76/16/21 | 0.826 | 0.784 | 0.804 | 0.751 |
| SVM (RBF) | alert_budget | -0.8743 | 279 | 0.38 | 78/201/19 | 0.28 | 0.804 | 0.415 | 0.672 |
| SVM (RBF) | oracle | -0.7887 | 79 | 0.108 | 68/11/29 | 0.861 | 0.701 | 0.773 | 0.753 |
| Random Forest | f1_pooled | 0.335 | 79 | 0.108 | 70/9/27 | 0.886 | 0.722 | 0.795 | 0.704 |
| Random Forest | f1_fold_median | 0.35 | 77 | 0.105 | 70/7/27 | 0.909 | 0.722 | 0.805 | 0.705 |
| Random Forest | cost_global | 0.23 | 86 | 0.117 | 72/14/25 | 0.837 | 0.742 | 0.787 | 0.75 |
| Random Forest | cost_amount_aware | 32.54 | 87 | 0.118 | 26/61/71 | 0.299 | 0.268 | 0.283 | 0.731 |
| Random Forest | alert_budget | 0.035 | 261 | 0.355 | 80/181/17 | 0.307 | 0.825 | 0.447 | 0.68 |
| Random Forest | oracle | 0.23 | 86 | 0.117 | 72/14/25 | 0.837 | 0.742 | 0.787 | 0.75 |
| AdaBoost | f1_pooled | 0.5126 | 73 | 0.099 | 65/8/32 | 0.89 | 0.67 | 0.765 | 0.664 |
| AdaBoost | f1_fold_median | 0.4581 | 103 | 0.14 | 73/30/24 | 0.709 | 0.753 | 0.73 | 0.715 |
| AdaBoost | cost_global | 0.4402 | 144 | 0.196 | 76/68/21 | 0.528 | 0.784 | 0.631 | 0.697 |
| AdaBoost | cost_amount_aware | 430.5 | 378 | 0.515 | 4/374/93 | 0.011 | 0.041 | 0.017 | 0.178 |
| AdaBoost | alert_budget | 0.3901 | 941 | 1.281 | 84/857/13 | 0.089 | 0.866 | 0.162 | 0.474 |
| AdaBoost | oracle | 0.4842 | 82 | 0.112 | 71/11/26 | 0.866 | 0.732 | 0.793 | 0.723 |
| XGBoost | f1_pooled | 0.2811 | 77 | 0.105 | 68/9/29 | 0.883 | 0.701 | 0.782 | 0.712 |
| XGBoost | f1_fold_median | 0.2305 | 77 | 0.105 | 68/9/29 | 0.883 | 0.701 | 0.782 | 0.712 |
| XGBoost | cost_global | 0.2305 | 77 | 0.105 | 68/9/29 | 0.883 | 0.701 | 0.782 | 0.712 |
| XGBoost | cost_amount_aware | 2.567 | 102 | 0.139 | 37/65/60 | 0.363 | 0.381 | 0.372 | 0.774 |
| XGBoost | alert_budget | 0.001967 | 347 | 0.473 | 79/268/18 | 0.228 | 0.814 | 0.356 | 0.696 |
| XGBoost | oracle | 0.005643 | 181 | 0.246 | 79/102/18 | 0.436 | 0.814 | 0.568 | 0.767 |
| MLP | f1_pooled | 0.7505 | 77 | 0.105 | 70/7/27 | 0.909 | 0.722 | 0.805 | 0.753 |
| MLP | f1_fold_median | 0.4221 | 100 | 0.136 | 75/25/22 | 0.75 | 0.773 | 0.761 | 0.747 |
| MLP | cost_global | 0.0788 | 227 | 0.309 | 79/148/18 | 0.348 | 0.814 | 0.488 | 0.724 |
| MLP | cost_amount_aware | 15.46 | 161 | 0.219 | 32/129/65 | 0.199 | 0.33 | 0.248 | 0.839 |
| MLP | alert_budget | 0.01151 | 927 | 1.262 | 83/844/14 | 0.09 | 0.856 | 0.162 | 0.521 |
| MLP | oracle | 0.654 | 85 | 0.116 | 72/13/25 | 0.847 | 0.742 | 0.791 | 0.753 |
| Isolation Forest | f1_pooled | 0.634 | 85 | 0.116 | 0/85/97 | 0.0 | 0.0 | 0.0 | -0.037 |
| Isolation Forest | f1_fold_median | 0.6209 | 100 | 0.136 | 0/100/97 | 0.0 | 0.0 | 0.0 | -0.043 |
| Isolation Forest | cost_global | 0.4905 | 985 | 1.341 | 62/923/35 | 0.063 | 0.639 | 0.115 | 0.25 |
| Isolation Forest | alert_budget | 0.5598 | 309 | 0.421 | 36/273/61 | 0.117 | 0.371 | 0.177 | 0.13 |
| Isolation Forest | oracle | 0.5204 | 620 | 0.844 | 57/563/40 | 0.092 | 0.588 | 0.159 | 0.321 |
| Autoencoder | f1_pooled | 9.055 | 202 | 0.275 | 22/180/75 | 0.109 | 0.227 | 0.147 | -0.068 |
| Autoencoder | f1_fold_median | 9.617 | 189 | 0.257 | 20/169/77 | 0.106 | 0.206 | 0.14 | -0.063 |
| Autoencoder | cost_global | 3.394 | 767 | 1.044 | 71/696/26 | 0.093 | 0.732 | 0.164 | 0.401 |
| Autoencoder | alert_budget | 5.215 | 475 | 0.647 | 56/419/41 | 0.118 | 0.577 | 0.196 | 0.254 |
| Autoencoder | oracle | 4.347 | 574 | 0.782 | 62/512/35 | 0.108 | 0.639 | 0.185 | 0.428 |

## Stability: per-fold max-F1 thresholds

| model | per-fold max-F1 thresholds | pooled |
|---|---|---|
| Logistic Regression | 0.112 / 0.0312 / 0.0269 / 0.0559 / 0.0683 | 0.0415 |
| Naive Bayes | 0.999 / 1 / 1 / 1 / 1 | 1 |
| KNN | 0.197 / 0.0742 / 0.0944 / 0.509 / 0.408 | 0.197 |
| Decision Tree | 0.152 / 0.25 / 0.25 / 0.95 / 0.65 | 0.15 |
| SVM (RBF) | -0.834 / -0.813 / -0.803 / -0.853 / -0.684 | -0.834 |
| Random Forest | 0.335 / 0.29 / 0.56 / 0.35 / 0.355 | 0.335 |
| AdaBoost | 0.437 / 0.443 / 0.458 / 0.517 / 0.504 | 0.513 |
| XGBoost | 0.128 / 0.231 / 0.072 / 0.959 / 0.499 | 0.281 |
| MLP | 0.422 / 0.185 / 0.195 / 0.939 / 0.82 | 0.75 |
| Isolation Forest | 0.689 / 0.621 / 0.603 / 0.634 / 0.489 | 0.634 |
| Autoencoder | 9.62 / 9.09 / 14.5 / 12.8 / 3.39 | 9.05 |

## Cost-rule sensitivity to the review cost C_a

| model | C_a | rule | alerts | recall | precision | savings | oracle_savings |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 1.0 | cost_global | 942 | 0.856 | 0.088 | 0.714 | 0.776 |
| Logistic Regression | 5.0 | cost_global | 162 | 0.804 | 0.481 | 0.701 | 0.71 |
| Logistic Regression | 25.0 | cost_global | 151 | 0.804 | 0.517 | 0.446 | 0.534 |
| Naive Bayes | 1.0 | cost_global | 2427 | 0.845 | 0.034 | 0.585 | 0.665 |
| Naive Bayes | 5.0 | cost_global | 1204 | 0.732 | 0.059 | 0.21 | 0.23 |
| Naive Bayes | 25.0 | cost_global | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| KNN | 1.0 | cost_global | 123 | 0.784 | 0.618 | 0.78 | 0.812 |
| KNN | 5.0 | cost_global | 123 | 0.784 | 0.618 | 0.738 | 0.749 |
| KNN | 25.0 | cost_global | 89 | 0.742 | 0.809 | 0.595 | 0.598 |
| Decision Tree | 1.0 | cost_global | 107 | 0.732 | 0.664 | 0.75 | 0.75 |
| Decision Tree | 5.0 | cost_global | 85 | 0.722 | 0.824 | 0.697 | 0.716 |
| Decision Tree | 25.0 | cost_global | 85 | 0.722 | 0.824 | 0.55 | 0.55 |
| SVM (RBF) | 1.0 | cost_global | 718 | 0.856 | 0.116 | 0.732 | 0.783 |
| SVM (RBF) | 5.0 | cost_global | 92 | 0.784 | 0.826 | 0.751 | 0.753 |
| SVM (RBF) | 25.0 | cost_global | 92 | 0.784 | 0.826 | 0.592 | 0.617 |
| Random Forest | 1.0 | cost_global | 197 | 0.794 | 0.391 | 0.77 | 0.78 |
| Random Forest | 5.0 | cost_global | 86 | 0.742 | 0.837 | 0.75 | 0.75 |
| Random Forest | 25.0 | cost_global | 75 | 0.722 | 0.933 | 0.577 | 0.602 |
| AdaBoost | 1.0 | cost_global | 1852 | 0.876 | 0.046 | 0.736 | 0.831 |
| AdaBoost | 5.0 | cost_global | 144 | 0.784 | 0.528 | 0.697 | 0.723 |
| AdaBoost | 25.0 | cost_global | 61 | 0.598 | 0.951 | 0.329 | 0.582 |
| XGBoost | 1.0 | cost_global | 640 | 0.825 | 0.125 | 0.791 | 0.83 |
| XGBoost | 5.0 | cost_global | 77 | 0.701 | 0.883 | 0.712 | 0.767 |
| XGBoost | 25.0 | cost_global | 66 | 0.649 | 0.955 | 0.429 | 0.592 |
| MLP | 1.0 | cost_global | 227 | 0.814 | 0.348 | 0.803 | 0.872 |
| MLP | 5.0 | cost_global | 227 | 0.814 | 0.348 | 0.724 | 0.753 |
| MLP | 25.0 | cost_global | 86 | 0.742 | 0.837 | 0.604 | 0.621 |
| Isolation Forest | 1.0 | cost_global | 2071 | 0.784 | 0.037 | 0.61 | 0.645 |
| Isolation Forest | 5.0 | cost_global | 985 | 0.639 | 0.063 | 0.25 | 0.321 |
| Isolation Forest | 25.0 | cost_global | 26 | 0.0 | 0.0 | -0.056 | 0.0 |
| Autoencoder | 1.0 | cost_global | 1111 | 0.773 | 0.068 | 0.692 | 0.707 |
| Autoencoder | 5.0 | cost_global | 767 | 0.732 | 0.093 | 0.401 | 0.428 |
| Autoencoder | 25.0 | cost_global | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
