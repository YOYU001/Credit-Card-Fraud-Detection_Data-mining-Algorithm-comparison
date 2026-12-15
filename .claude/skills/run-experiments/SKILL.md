---
name: run-experiments
description: 執行第 6～10 步的任一個實驗（ULB、Sparkov、PaySim）並產生結果表與圖：baselines（11 個演算法）、imbalance（class weight / undersampling / SMOTE / ADASYN）、thresholds（門檻規則與成本）、cv_shuffle（打亂 CV 對照依時間 CV）、learning_curves、final_model（最終模型的成本敏感度、SHAP、case study）、ablation（拿掉歷史特徵；PaySim 另有「加回禁用的餘額欄位」）、stacking（用 OOF 分數訓練 meta model，和 XGBoost 比較）。新增或修改模型、參數網格、前處理資料或實驗程式之後使用，或只想重畫表和圖時使用。
---

# run-experiments

## 用途

一個指令跑完第 6～10 步的其中一個實驗，並把 log 寫進 `logs/`。所有實驗都遵守 `AGENTS.md` §4 的評估規則：

- 只在 train 期間做 `TimeSeriesSplit` 交叉驗證。
- 門檻只用 out-of-fold 分數決定。
- test 只評一次。

| `--experiment` | 步驟 | 做什麼 | 程式 |
|---|---|---|---|
| `baselines` | 6 | 11 個演算法、自然比例：用 CV 選參數 → 用 OOF 選門檻 → refit → test | `src/baselines.py` |
| `imbalance` | 7a | LR / RF / XGBoost / MLP 固定第 6 步的最佳參數，比較 class weight、undersampling、SMOTE、ADASYN（比例 1:10，放在 `imblearn` pipeline 裡） | `src/imbalance.py` |
| `thresholds` | 7b | 從已存的分數比較門檻規則：F1 最大、各折中位數、金額成本、金額 × 分數、固定告警量，以及只當參考的 oracle | `src/thresholds.py` |
| `cv_shuffle` | 7c | 只做 Sparkov。打亂的 StratifiedKFold、依卡號分組的打亂 CV，對照 TimeSeriesSplit 和 test，看打亂讓分數虛高多少 | `src/cv_shuffle.py` |
| `learning_curves` | 7d | 驗證期間固定，訓練資料從 5% 加到 100%，比較隨機抽樣和最近的資料 | `src/learning_curves.py` |
| `final_model` | 8a | 最終模型（XGBoost、自然比例、C_a = 5 的成本門檻；PaySim 乘以 3,600 = 18,000）：重建並核對第 6 步分數、審查成本 1/5/20/50（PaySim 同樣乘以 3,600）的敏感度、最佳門檻隨時間的漂移、SHAP 與 permutation importance、TP/FP/FN/TN case study、金額最大的 FN | `src/final_model.py` |
| `ablation` | 8b | Sparkov 和 PaySim。用跟第 6 步完全相同的流程重跑 XGBoost / RF / MLP / LR。變體：`no_history`（Sparkov 拿掉 8 個每張卡的歷史特徵；PaySim 拿掉 7 個收款帳戶歷史特徵），以及只有 PaySim 的 `with_balances`（加回資料集說明禁止使用的 6 個餘額 `demo_*` 欄位，量化它們讓分數虛高多少）。報表的 change = 變體 − 全部特徵 | `src/ablation.py` |
| `stacking` | 9 | 不重新訓練任何 base model。用第 6 步存下的 OOF 分數（XGBoost + MLP + Autoencoder 為主，另有 xgb+mlp、全部 11 個、無訓練的平均 z 分數）訓練 LR meta model；C 用 OOF 列上依時間的 CV 選（用 1..k 折訓練、驗證 k+1 折）；門檻 = C_a = 5 的成本門檻（PaySim 18,000）；最後和 XGBoost 比 test PR-AUC，附 paired bootstrap 信賴區間（Sparkov 以卡號、PaySim 以收款帳戶為 cluster） | `src/stacking.py` |

這些實驗共用 `src/runner.py` 的 `fit_and_score` / `cross_validate`，評分方式因此完全一致。

## 什麼時候用

- 第一次跑某個實驗，或改了 `src/models.py`、某個實驗程式、`data/processed/` 之後。
  - 改了 Sparkov 或 PaySim 特徵要先跑 `leakage-check`。
- 只想重畫表和圖時，用 `--report-only`。
- 有先後順序：
  - `thresholds` 讀的是 baselines 存下的分數（`data/predictions/`），要在 `baselines` 之後跑；
  - `imbalance`、`cv_shuffle`、`learning_curves` 都會讀 baselines 選出的最佳參數；
  - `final_model` 讀 baselines 的最佳參數和分數；`ablation` 的報表拿 baselines 結果當對照；`stacking` 讀 baselines 存下的 11 個模型分數（`data/predictions/`）。

## 怎麼執行

在專案根目錄執行，使用專案 conda 環境的 python：

```powershell
$py = "C:\Users\User\anaconda3\envs\data_mining_final_project\python.exe"
& $py .claude/skills/run-experiments/scripts/run_experiment.py --experiment baselines --dataset ulb
& $py .claude/skills/run-experiments/scripts/run_experiment.py --experiment baselines --dataset sparkov --models xgb,rf --force
& $py .claude/skills/run-experiments/scripts/run_experiment.py --experiment imbalance --dataset all
& $py .claude/skills/run-experiments/scripts/run_experiment.py --experiment thresholds
& $py .claude/skills/run-experiments/scripts/run_experiment.py --experiment cv_shuffle
& $py .claude/skills/run-experiments/scripts/run_experiment.py --experiment learning_curves --dataset all --report-only
& $py .claude/skills/run-experiments/scripts/run_experiment.py --experiment final_model --dataset all
& $py .claude/skills/run-experiments/scripts/run_experiment.py --experiment ablation --dataset paysim
& $py .claude/skills/run-experiments/scripts/run_experiment.py --experiment stacking --dataset all
```

參數：
- `--experiment`：`baselines|imbalance|thresholds|cv_shuffle|learning_curves|final_model|ablation|stacking`，必填。
- `--dataset ulb|sparkov|paysim|all`：預設 `all`。`cv_shuffle` 只支援 Sparkov；`ablation` 支援 Sparkov 和 PaySim（Sparkov 跑 `no_history`，PaySim 跑 `no_history` 和 `with_balances`）。
- `--models`：逗號分隔的模型代號。baselines 可用 `lr,nb,knn,dt,svm,rf,ada,xgb,mlp,iforest,ae`；其他實驗是 `lr,rf,xgb,mlp`。預設為該實驗的全部模型。
- `--force`：已有結果的也重跑（預設會跳過）。
- `--report-only`：不訓練，只重建表和圖。

`thresholds` 不需要訓練，幾秒內跑完，每次都會重算。`final_model` 每次也都全部重算（只 refit 一個 XGBoost：ULB 約 1 分鐘、Sparkov 約 4 分鐘），沒有 `--report-only`。`stacking` 也每次重算（ULB 約 2 分鐘、Sparkov 大部分時間花在 bootstrap），只有用 `--dataset all` 且所有資料集都成功時，才會自動畫各資料集並排的合併圖 `results/stacking/stacking.png`；只跑一個資料集時不畫，避免混用新舊結果（要單獨重畫：`& $py src/stacking.py --figure`）。

## 輸入與輸出

- 輸入：
  - `data/processed/{ds}_train.parquet`、`{ds}_test.parquet`；
  - baselines 的結果 `results/baselines/{ds}/models/*.json` 和分數 `data/predictions/{ds}/*.npz`。
- 輸出：每個實驗都寫到 `results/<experiment>/{ds}/`，裡面有：
  - `summary.md`、`summary.csv`；
  - 一張圖；
  - `models/*.json`：每個設定、每一折的細節。
- 各實驗特有的檔案：
  - `baselines`：`folds.csv`、`pr_auc_train_cv_test.png`、`pr_curves_test.png`，以及逐筆分數 `data/predictions/{ds}/<model>.npz`（不進 git）。
  - `imbalance`：`imbalance_pr_auc.png`，以及逐筆分數 `data/predictions/{ds}/imbalance/`。
  - `thresholds`：`thresholds.json`、`cost_sensitivity.csv`、`threshold_rules.png`。
  - `cv_shuffle`：`results/cv_shuffle/sparkov/cv_shuffle.png`。
  - `learning_curves`：`learning_curves.csv`、`learning_curves.png`。
  - `final_model`：`final_model.json`、`cost_sensitivity.csv`/`.png`、`cost_threshold_drift.csv`、`importance.csv`/`.png`、`shap_beeswarm.png`、`case_studies.csv`、`large_fn.csv`、`cell_profile.csv`、`fn_vs_tp_shap.csv`（沒有 `models/`）。
  - `stacking`：`results.csv`（每個單一模型與 stack 的 meta-CV / test PR-AUC、成本門檻結果、和 XGBoost 的差距與 bootstrap 信賴區間）、`stacking.json`（meta model 的 C 與係數），以及 `results/stacking/stacking.png`。
  - `ablation`：`results/ablation/{ds}/{variant}/models/*.json`、`results/ablation/{ds}/summary.md`、`summary.csv`、`ablation.png`，以及逐筆分數 `data/predictions/{ds}/ablation_{variant}/`。
- log：`logs/<experiment>_{ds}.log`（不進 git）。

## 注意事項

- 腳本的 exit code 不是 0，就表示有資料集失敗，請看 log。訓練失敗時不會重建報表，舊的 summary 會保留。
- 跳過規則：
  - `baselines`、`imbalance`、`ablation` 會比對 protocol 指紋（參數、資料 hash、fold 邊界、seed…），完全相同才跳過，不同就自動重跑。
  - `cv_shuffle` 和 `learning_curves` 只要結果檔存在就跳過。
  - 改了程式邏輯（例如評分方式）時，指紋偵測不到，請一定要加 `--force`。
- 有些 baselines 模型會先把訓練資料抽樣到上限筆數，抽樣保留原本的詐騙比例：
  - SVM：三個資料集都是 5 萬筆；
  - KNN：Sparkov、PaySim 20 萬筆；
  - AdaBoost：Sparkov、PaySim 30 萬筆；
  - Autoencoder：Sparkov、PaySim 30 萬筆。

  驗證集和 test 一律全部評分。
- Sparkov 和 PaySim 很耗時，請放到背景執行並看 log：
  - baselines 全部要數十分鐘以上（PaySim 約 1 小時）；
  - imbalance 約 1 小時；PaySim 的 ablation 兩個變體合計約 50 分鐘。
- 同時平行跑的 fold 數由 `src/runner.py` 的 `FOLD_JOBS` 控制。機器可用記憶體約 7～8 GB，不要調太高；也不要同時跑兩個 Sparkov 或 PaySim 實驗。
- 解讀時要注意：
  - `thresholds` 和 `final_model` 的 `oracle` 是事後在 test 上挑的最佳「單一分數門檻」，只是分數門檻這類規則的上限參考，不能當作可用的方法；金額 × 分數規則屬於另一類，可能超過它；
  - `alert_budget` 的門檻是 OOF 分數的第 99.5 百分位，直接套到 test，所以 test 上實際的告警比例會偏離 0.5%（這正是漂移的證據）；
  - `final_model` 的 SHAP、permutation importance 和 case study 都是在 test 上做的分析，沒有用來做任何選擇；`card_frauds_before`（Sparkov）和 `dest_frauds_before`（PaySim）用到標籤，只是分析欄位，絕不能當特徵；
  - PaySim 的 `with_balances` 只是示範洩漏欄位的影響，結果不能拿來選任何東西；
  - `cv_shuffle` 是唯一會打亂時間順序的實驗，只用來量化打亂 CV 讓分數虛高多少，不能用來選任何東西。
- test 只用來回報結果。不可以看了 test 結果再回頭改設定；如果要改，報告中要明確說明。
