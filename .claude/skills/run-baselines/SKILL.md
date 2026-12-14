---
name: run-baselines
description: 在 ULB 或 Sparkov 上訓練並評估 11 個演算法（TimeSeriesSplit CV 選參數 → OOF 選門檻 → 全 train refit → test 只評一次），並產生結果表與圖。新增或修改模型、調整參數網格、重新產生前處理資料之後使用。
---

# run-baselines

## 用途

一個指令跑完第 6 步的 baseline 實驗流程（細節見 `src/baselines.py` 開頭說明與 `AGENTS.md` §4）：

1. 只在 train 期間做 `TimeSeriesSplit`（預設 5 折；若某個驗證折詐騙少於 30 筆就自動減折）。
2. 每個參數組合都在每一折評分（PR-AUC、ROC-AUC，以及訓練資料上的 PR-AUC，用來看 overfitting）。
3. 用 CV 平均 PR-AUC 選最佳參數；用 out-of-fold 預測選 F1 最大的門檻（test 不參與任何選擇）。
4. 用最佳參數在整個 train 期間 refit，對鎖住的 test 評分一次。
5. 產生報表：`summary.md`、`summary.csv`、`folds.csv`，以及兩張圖。

Baseline 不處理不平衡（自然比例）。不平衡處理方法的比較在第 7 步。

## 什麼時候用

- 第一次跑 baseline，或改了 `src/models.py`（模型、參數網格、`max_train` 上限）之後。
- 重新產生 `data/processed/` 之後（例如改了 Sparkov 特徵，要先跑 `leakage-check`）。
- 只想重畫表和圖時，用 `--report-only`。

## 怎麼執行

在專案根目錄執行（用專案 conda 環境的 python）：

```powershell
& "C:\Users\User\anaconda3\envs\data_mining_final_project\python.exe" .claude/skills/run-baselines/scripts/run_baselines.py --dataset ulb
& "C:\Users\User\anaconda3\envs\data_mining_final_project\python.exe" .claude/skills/run-baselines/scripts/run_baselines.py --dataset sparkov --models xgb,rf --force
& "C:\Users\User\anaconda3\envs\data_mining_final_project\python.exe" .claude/skills/run-baselines/scripts/run_baselines.py --dataset all --report-only
```

參數：
- `--dataset ulb|sparkov|all`
- `--models`：逗號分隔的模型代號 `lr,nb,knn,dt,svm,rf,ada,xgb,mlp,iforest,ae`（預設全部）
- `--force`：已有結果的模型也重跑（預設會跳過）
- `--report-only`：不訓練，只重建表和圖

Sparkov 全部 11 個模型要跑很久（數十分鐘以上），請放到背景執行，並看 log。

## 輸入與輸出

- 輸入：`data/processed/{ds}_train.parquet`、`{ds}_test.parquet`；特徵清單來自 `results/preprocess/ulb_preprocess.json` 和 `src/preprocess.py`。
- 輸出：
  - `results/baselines/{ds}/models/<model>.json`：每個參數組合、每一折的分數，以及 refit 和 test 的結果
  - `results/baselines/{ds}/folds.csv`：每一折的筆數、詐騙數與詐騙比例
  - `results/baselines/{ds}/summary.md` / `summary.csv`：主結果表
  - `results/baselines/{ds}/pr_auc_train_cv_test.png`：train、CV、test 的 PR-AUC 比較（看 overfitting）
  - `results/baselines/{ds}/pr_curves_test.png`：CV 前 5 名模型在 test 上的 PR 曲線
  - `data/predictions/{ds}/<model>.npz`：OOF 和 test 的逐筆分數（不進 git；之後做 case study 和 stacking 會用到）
  - `logs/baselines_{ds}.log`

## 注意事項

- 腳本的 exit code 不是 0，就代表有某個資料集訓練或出報表失敗。這時去看 log。
- 已經有結果的模型會自動跳過，但前提是 protocol 指紋完全一致：參數網格、筆數上限、資料內容的 hash、模型的固定參數、seed、fold 邊界、門檻規則。只要有任何一項不同，就會自動重跑。如果改的是程式邏輯本身（例如評分方式），指紋偵測不到，請一定要加 `--force`。
- 有些模型會先把訓練資料隨機抽樣到上限筆數，抽樣保留原本的詐騙比例：SVM（兩個資料集都是 5 萬筆）、KNN（Sparkov 20 萬筆）、AdaBoost（Sparkov 30 萬筆）、Autoencoder（Sparkov 30 萬筆）。驗證集和 test 一律全部評分。
- 訓練失敗（exit code 不是 0）時，不會重建報表，舊的 summary 會保留。- 同時平行跑的 fold 數由 `FOLD_JOBS`（`src/baselines.py`）控制。機器可用記憶體大約 7–8 GB，不要調太高。
- test 只用來回報結果。不可以看了 test 結果再回頭改參數網格或門檻；要改，就要在報告中明確說明。
