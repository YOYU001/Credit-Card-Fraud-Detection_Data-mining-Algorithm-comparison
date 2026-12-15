# PaySim diagnostics (saved scores only, nothing re-trained)

## Fold-4 collapse

- fold 4 steps: 254-306
- legit TRANSFER median amount, steps 304-305: 4283203
- legit TRANSFER median amount, other fold-4 steps: 406257
- legit TRANSFER median amount, whole train excl. 304-305: 481605
- legit TRANSFER rows per burst step: {304: 3459, 305: 3536}
- RF top-2000 fold-4 OOF rows: FP from steps 304-305: 1727
- RF top-2000 fold-4 OOF rows: FP total: 1904

## Imbalance methods: is the test gain a prevalence effect?

Test prevalence 0.771%, train 0.178%. Frauds re-weighted by the odds ratio so the test set has the train prevalence; the ranking of each model is unchanged by this.

| model / method | test PR-AUC | test PR-AUC at train prevalence (0.178%) | test steps <= 549 | test steps > 549 |
|---|---|---|---|---|
| XGBoost / none | 0.414 | 0.199 | 0.375 | 0.491 |
| XGBoost / class weight | 0.528 | 0.351 | 0.486 | 0.625 |
| XGBoost / undersampling | 0.522 | 0.342 | 0.486 | 0.602 |
| XGBoost / SMOTE | 0.517 | 0.336 | 0.472 | 0.616 |
| XGBoost / ADASYN | 0.517 | 0.339 | 0.474 | 0.61 |
| MLP / none | 0.442 | 0.245 | 0.408 | 0.52 |
| MLP / class weight | 0.541 | 0.37 | 0.498 | 0.638 |
| MLP / undersampling | 0.56 | 0.406 | 0.518 | 0.657 |
| Random Forest / none | 0.297 | 0.106 | 0.27 | 0.346 |
| Random Forest / undersampling | 0.388 | 0.164 | 0.344 | 0.481 |
