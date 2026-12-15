# EDA summary: PaySim (simulated mobile money, 30 days)

- Rows × columns: 6,362,620 × 11; missing values: 0; steps 1–743 (1 step = 1 hour)
- Fraud: 8,213 / 6,362,620 = 0.1291%
- Fraud only in TRANSFER and CASH_OUT (also in the train period: ['CASH_OUT', 'TRANSFER']). Modelling set = those two types: 2,770,409 rows, 0.2965% fraud
- isFlaggedFraud: 16 rows (all fraud): a simulator rule, not used
- Split: time order, cut after step 354 (80% of the modelling rows). Train steps [1, 354]: 2,217,905 rows, 3,955 frauds (0.1783%); test steps [355, 743]: 552,504 rows, 4,258 frauds (0.7707%)
- Alternative (80% of the time range, cut after step 594) would leave 51,286 test rows at 3.2251% fraud: legit volume collapses late in the month while frauds per step stay flat (figure `volume_over_time.png`)
- Origin accounts repeating: 9,298 of 6,353,307 (no origin history possible); destination accounts: 2,722,362; TRANSFER/CASH_OUT destinations seen in an earlier step: legit 84.89%, fraud 36.73%
- Fraud amount capped at 10,000,000 in 3.49% of frauds

## Balance columns (why they are dropped)

The dataset note says detected frauds are cancelled, so the balance columns must not be used. They nearly reveal the label (% of rows, TRANSFER + CASH_OUT, full data, descriptive):

| index | legit | fraud |
|---|---|---|
| origin balance adds up (old - amount = new) | 9.49 | 99.45 |
| amount = full origin balance | 0.0 | 97.82 |
| destination balances both 0 | 0.06 | 49.63 |

## Fraud by type (full data)

| type | rows | fraud | fraud_rate_pct |
|---|---|---|---|
| CASH_IN | 1399284 | 0 | 0.0 |
| CASH_OUT | 2237500 | 4116 | 0.184 |
| DEBIT | 41432 | 0 | 0.0 |
| PAYMENT | 2151495 | 0 | 0.0 |
| TRANSFER | 532909 | 4097 | 0.7688 |

## TimeSeriesSplit folds on the train part

| n_splits | fold | train_rows | train_fraud | val_rows | val_fraud | val_fraud_ratio_pct | enough_fraud |
|---|---|---|---|---|---|---|---|
| 3 | 1 | 554477 | 1538 | 554476 | 744 | 0.1342 | True |
| 3 | 2 | 1108953 | 2282 | 554476 | 897 | 0.1618 | True |
| 3 | 3 | 1663429 | 3179 | 554476 | 776 | 0.14 | True |
| 4 | 1 | 443581 | 527 | 443581 | 1515 | 0.3415 | True |
| 4 | 2 | 887162 | 2042 | 443581 | 593 | 0.1337 | True |
| 4 | 3 | 1330743 | 2635 | 443581 | 762 | 0.1718 | True |
| 4 | 4 | 1774324 | 3397 | 443581 | 558 | 0.1258 | True |
| 5 | 1 | 369655 | 472 | 369650 | 1336 | 0.3614 | True |
| 5 | 2 | 739305 | 1808 | 369650 | 474 | 0.1282 | True |
| 5 | 3 | 1108955 | 2282 | 369650 | 591 | 0.1599 | True |
| 5 | 4 | 1478605 | 2873 | 369650 | 570 | 0.1542 | True |
| 5 | 5 | 1848255 | 3443 | 369650 | 512 | 0.1385 | True |
