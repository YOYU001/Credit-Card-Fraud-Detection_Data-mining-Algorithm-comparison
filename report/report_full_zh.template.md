# 信用卡詐騙偵測：完整實驗結果

ECE 50836 Introduction to Data Mining（Fall 2026）期末專題　｜　作者：〔姓名 / 學號〕

> 這份是**完整版**，收錄這次所有實驗的結果，可以當作補充資料；4 頁的精簡版是 `report_draft_zh.docx`。
> 除了表 1（資料集統計）、表 3（演算法設定）和表 13（最終模型）是手寫的，其他表格都是程式直接從 `results/` 的結果檔產生的（`src/build_full_report.py`），不是手抄的；手寫的三個表已經和結果檔核對過。
> 數字寫法：「.968」= 0.968；「.796 ± .043」= 5 折交叉驗證的平均 ± 標準差。

## 1. 實驗目的

銀行要在每筆交易發生時決定要不要擋下來：漏掉一筆詐騙就賠掉整筆金額，誤報太多又浪費審核人力。我們把它當成**極度不平衡的分類問題**（詐騙不到 1%）：

- **輸入**：一筆交易的金額、時間，以及帳戶「在這筆之前」的紀錄。
- **輸出**：0～1 的詐騙分數，超過分數線就發出警示。

另外也試了**異常偵測**：只看正常交易，把不像正常的交易當成可疑。

我們想回答兩個問題：
1. 11 種演算法中哪個最好？為什麼？跟資料特性有什麼關係？
2. 面對「詐騙太少、資料隨時間改變、可用資訊有限」三個難處，哪些方法真的有用？

## 2. 資料集與前處理

### 2.1 三個資料集

**表 1　三個資料集的基本資料**

| | ULB Credit Card Fraud | Sparkov（模擬） | PaySim（模擬） |
|---|---|---|---|
| 連結 | [kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | [kaggle.com/datasets/kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) | [kaggle.com/datasets/ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1) |
| 來源 | 歐洲持卡人 2013 年 9 月的真實刷卡紀錄 | 用 Sparkov 程式模擬的美國刷卡紀錄 | 參考非洲某行動支付服務的真實紀錄模擬出來的轉帳資料 |
| 時間長度 | 2 天 | 2019-01 到 2020-12（官方已分好 train / test 檔，以 2020-06-21 為界） | 30 天（743 小時） |
| 筆數 / 詐騙數（比例） | 284,807 / 492（0.173%） | 1,852,394 / 9,651（0.521%） | 全部 6,362,620 / 8,213（0.129%）；只用 TRANSFER 和 CASH_OUT 兩種交易（只有這兩種有詐騙）：2,770,409 / 8,213（0.297%） |
| Train / Test 筆數 | 210,292 / 73,434（去重複後） | 1,296,675 / 555,719 | 2,217,905 / 552,504 |
| 詐騙比例（訓練期間 → 測試期間） | 0.179% → 0.132% | 0.579% → 0.386% | 0.178% → 0.771% |
| 欄位 | `Time`、`Amount`、V1–V28（PCA 匿名化） | 金額、類別、時間、持卡人、商家、地點 | 交易類型、金額、帳戶 ID、交易前後餘額 |

**資料分析（EDA）發現**
- **ULB**
  - 詐騙金額的中位數 9.25，正常交易是 22.0：詐騙反而比較小額。
  - 和詐騙最相關的欄位是 V17、V14、V12、V10（都是負相關）。
  - 有 1,081 筆完全重複的資料，其中 19 筆是詐騙。
- **Sparkov**
  - 999 張卡、693 個商家、14 個消費類別。
  - 詐騙金額中位數 390，正常交易只有 47.24。
  - 詐騙集中在晚上 10 點到凌晨 4 點（每小時詐騙比例 1.3～2.6%，其他時段約 0.1%），以及 shopping_net、misc_net、grocery_pos 三個類別。
  - test 期間的詐騙比例比 train 低（0.39% vs 0.58%）。
- **PaySim**
  - 五種交易類型（CASH_IN、CASH_OUT、DEBIT、PAYMENT、TRANSFER）中，8,213 筆詐騙全部出現在 TRANSFER（532,909 筆中 4,097 筆詐騙）和 CASH_OUT（2,237,500 筆中 4,116 筆詐騙）。這符合模擬的詐騙手法：盜用帳戶後先 TRANSFER 到人頭帳戶，再 CASH_OUT 提領。
  - 所以只用這兩種交易建模；其他三種交易一律不發警示（固定規則）。
  - 正常交易幾乎都在白天，所以凌晨 5 點的詐騙比例高達 64%。
  - 收款帳戶「之前出現過」的比例：正常交易 84.9%，詐騙只有 36.7%。
  - 第 400 小時之後正常交易突然變很少，但每小時的詐騙數維持不變（圖 2）。

![圖 1](../results/eda/sparkov/fraud_by_hour.png){width=5}

**圖 1**　Sparkov 每小時的詐騙比例：深夜明顯偏高。

![圖 2](../results/report_figures/fig5_paysim_volume.png)

**圖 2**　PaySim 每小時的正常交易量（上）和詐騙數（下），虛線是 train / test 分界。

### 2.2 特徵

- **ULB（32 個特徵）**
  - V1–V28、`log_amount` = log(1 + 金額)。
  - 由 `Time` 算出相對小時，加上 sin / cos 版本，讓 23 點和 0 點被視為相鄰。
  - 先刪掉重複資料，避免同一筆同時出現在訓練和驗證資料裡。
- **Sparkov（17 個數值特徵 + 1 個類別特徵）**
  - 交易本身：`log_amt`、小時（含 sin / cos）、星期幾、消費類別（14 類，one-hot）。
  - 持卡人：年齡、性別、城市人口（取 log）、住家到商家的距離。
  - **8 個「這張卡過去的紀錄」**：
    - `n_txn_1h`、`n_txn_24h`、`n_txn_7d`：過去 1 小時、24 小時、7 天刷了幾次；
    - `amt_sum_24h`：過去 24 小時刷了多少錢；
    - `card_mean_amt_past`、`amt_to_card_mean`：這張卡以前平均每筆多少錢、這筆是平均的幾倍；
    - `log_secs_since_prev`：距離上一筆多久；
    - `is_first_txn`：是不是這張卡的第一筆。
  - 在 train 期間，詐騙和正常交易的中位數差很多：`amt_to_card_mean` 5.16 vs 0.67，`amt_sum_24h` 1,674 vs 171。
  - 不用的欄位：姓名、地址、職業、交易編號、商家（693 類太多）、原始座標。
  - 時間欄位用 `trans_date_trans_time`。`unix_time` 被平移了約 7 年，同一張卡內還會時間倒退 559 次，所以不能用。
- **PaySim（12 個特徵）**
  - `log_amount`、`is_transfer`、小時（step mod 24，含 sin / cos）。
  - **7 個「收款帳戶過去的紀錄」**：是否為新帳戶、過去收款次數、過去 24 小時收款次數與金額、過去平均收款金額、本筆 / 平均、距上次收款多久。
  - **四個餘額欄位不用**：被抓到的詐騙會被取消，所以餘額會透露答案。實測 97.8% 的詐騙「轉出金額 = 帳戶全部餘額」（把帳戶轉光），正常交易幾乎沒有（0.0%）；另外 99.5% 的詐騙「交易前餘額 − 金額 = 交易後餘額」（帳目對得上），正常交易只有 9.5%。這個差異很可能是模擬程式記帳方式造成的（推測，沒有直接證據）。
  - `isFlaggedFraud`（模擬程式的規則，只有 16 筆）和 `nameOrig`（幾乎不會重複出現）也不用。

### 2.3 怎麼確保沒有偷看未來

- 「過去紀錄」特徵只用**嚴格更早**的交易計算。同一秒（PaySim 是同一小時）發生的交易不算「過去」。
- 從來不用答案（是不是詐騙）做特徵，例如沒有「過去被騙幾次」這種特徵。
- 自動檢查程式（skill `leakage-check`）的結果全部通過：
  - **重算比對**：Sparkov 隨機抽 2,386 筆（包含 88 筆同一秒的交易和每張卡的前兩筆），只用更早的資料重算，0 筆不一致。PaySim 抽 900 筆，也是 0 筆不一致。
  - **竄改未來**：把 test 期間的資料改掉，train 期間 1,296,675 筆的特徵完全沒變。
  - **確認檢查程式有效**：故意放進一個會偷看的錯誤（把當筆也算進視窗），檢查程式抓得到。
- 標準化、補值和重抽樣，都放在 Pipeline 裡，只在訓練資料上 fit。

## 3. 評估方法

### 3.1 評估流程

![圖 3](../results/report_figures/fig1_protocol.png)

**圖 3**　三個資料集共用的評估流程。

1. **依時間切分**
   - ULB：前 80% 的時間當 train。
   - Sparkov：用官方檔案。
   - PaySim：在累積到 80% 筆數的第 354 小時切開。用 80% 的時間來切的話，test 只剩 5 萬筆、詐騙比例 3.2%。
   - Test 只在所有決定都做完之後評分一次。
2. **交叉驗證**：在 train 裡做 5 折 `TimeSeriesSplit`。每一折都是「用前面訓練、用緊接著的下一段驗證」，不打亂順序。
3. **挑參數**：選 5 折平均 PR-AUC 最高的參數 → 用整個 train 重新訓練 → test 評分一次。
4. **分數線**：只用交叉驗證時的預測分數（out-of-fold，簡稱 OOF）決定，不看 test。
5. **詐騙太少**：基本版本不調整比例；重抽樣和加權只用在訓練資料上。

### 3.2 每一折的資料

每一折驗證資料的詐騙比例，就是那一折「亂猜」能得到的 PR-AUC。每折至少有 31 筆詐騙，所以 5 折都保留。

**表 2a　ULB 每一折**

{{folds:ulb}}

**表 2b　Sparkov 每一折**

{{folds:sparkov}}

**表 2c　PaySim 每一折**

{{folds:paysim}}

### 3.3 演算法設定

**表 3　演算法、固定設定和試的參數**

| 演算法 | 固定設定 | 試的參數 |
|---|---|---|
| Logistic Regression（LR） | 標準化、L2、lbfgs | C ∈ {0.01, 1} |
| Naive Bayes | Gaussian | var_smoothing ∈ {1e-9, 1e-3} |
| KNN | 標準化、距離加權；大資料最多 20 萬筆訓練 | k ∈ {5, 25} |
| Decision Tree | 葉子至少 20 筆 | 深度 ∈ {6, 12, 20} |
| SVM（RBF） | 標準化；最多 5 萬筆訓練 | C ∈ {0.1, 1} |
| Random Forest（RF） | 200 棵樹、max_features = sqrt | 葉子最少筆數 ∈ {1, 10} |
| AdaBoost | 200 回合、learning rate 0.5；大資料最多 30 萬筆 | 小樹深度 ∈ {1, 3} |
| XGBoost | 300 棵樹、learning rate 0.1、subsample 與 colsample 皆 0.8 | 深度 ∈ {4, 8} |
| MLP | 標準化、(64, 32)、batch 1024、最多 30 輪 | alpha ∈ {1e-4, 1e-2} |
| Isolation Forest | 200 棵樹，不看答案 | 取樣數 ∈ {256, 4096} |
| Autoencoder | (16, b, 16)，只用正常交易訓練；大資料最多 30 萬筆 | 中間層 b ∈ {4, 8} |

有筆數上限的模型是從訓練資料隨機抽樣，詐騙比例不變；驗證和測試資料一律全部評分。全部用 scikit-learn、imbalanced-learn、XGBoost，亂數種子 42。

### 3.4 指標和損失

- **PR-AUC**（主要指標）：模型能不能把詐騙排在前面；亂猜約等於詐騙比例。
- **其他指標**：
  - ROC-AUC；
  - Precision：警示中真的是詐騙的比例；
  - Recall：詐騙被抓到的比例；
  - F1、MCC。
  - Accuracy 只用來說明它會騙人。
- **損失**
  - 漏掉一筆詐騙損失其金額，每發一次警示花審核成本 C_a。
  - 節省率 = 1 − 總損失 / 詐騙總金額。
  - 刷卡資料 C_a = 5，是事先假設的數字，另外測了 1～50；PaySim 金額約大 3,600 倍，所以 C_a = 18,000（在看到 PaySim 門檻結果前就定好）。

## 4. 實驗結果

### 4.1 11 種演算法的比較（基準：不調整比例）

![圖 4](../results/report_figures/fig2_algorithms.png)

**圖 4**　黑點是交叉驗證 PR-AUC（平均 ± 標準差），綠色菱形是 test PR-AUC。

下面三個表的分數線都是「讓 OOF 的 F1 最高」。Train PR-AUC 是模型在自己的訓練資料上的分數，可以看有沒有過度擬合。

**表 4a　ULB（test 亂猜 = .0013）**

{{base:ulb}}

**表 4b　Sparkov（test 亂猜 = .0039）**

{{base:sparkov}}

**表 4c　PaySim（test 亂猜 = .0077）**

{{base:paysim}}

\* KNN 用自己的訓練資料評分時，距離是 0，所以 Train PR-AUC 一定是 1，不代表過度擬合。

**每一折的交叉驗證 PR-AUC**

**表 5a　ULB**

{{perfold:ulb}}

**表 5b　Sparkov**

{{perfold:sparkov}}

**表 5c　PaySim**

{{perfold:paysim}}

**從結果看到什麼**
- **XGBoost 在三個資料集的交叉驗證都是第一**，所以三個最終模型都是 XGBoost。RF、AdaBoost、MLP 緊追在後；LR、Naive Bayes 和兩個非監督方法在後段。
- **ULB 前 6 名其實差不多**：test 只差 .033（MLP .798 到 AdaBoost .765），和交叉驗證的標準差（.03～.09）同一個量級。test 只有 97 筆詐騙，看不出明確贏家。
- **PaySim 的交叉驗證和 test 分數不能直接比**：test 期間的詐騙比例（0.771%）是 train（0.178%）的 4 倍，亂猜的分數也跟著變高，所以表 4c 很多模型的 test 比交叉驗證高（例如 LR .140 → .324），不代表模型在 test 上變好。
- **Sparkov 的分數隨資料量變好**：11 個模型的第 5 折都比第 1 折好。但部分原因是驗證資料的詐騙比例也變了（0.49% → 0.63%），所以另外用學習曲線確認（4.5 節）。
- **PaySim 第 4 折大崩盤**：大部分模型掉到 .03～.17（RF .037、Decision Tree .032、KNN .037），XGBoost 還有 .348（原因見 4.10 節）。
- **SVM 在 ULB 的 test（.781）比交叉驗證（.647）高很多**：換 10 組不同的 5 萬筆訓練資料，test 平均是 .757 ± .008，所以 .781 有點幸運。剩下的差距來自不同時期難度不同。
- **ROC-AUC 和 Accuracy 會騙人**：ULB 上的 Naive Bayes ROC-AUC 有 .962，PR-AUC 卻只有 .050；所有模型的 Accuracy 都在 .98 以上。
- **Isolation Forest 在 ULB 用 F1 規則會失敗**：它在 test 上 1 筆詐騙都沒抓到（Autoencoder 抓到 22 筆）。交叉驗證選出的分數線換到 test 時期就不適用了。

### 4.2 處理「詐騙太少」：重抽樣和加權

用 LR、RF、XGBoost、MLP 四個模型，固定 4.1 節選出的參數，比較四種方法：
- class weight：加重詐騙的權重；
- undersampling：丟掉部分正常交易，詐騙：正常 = 1：10；
- SMOTE、ADASYN：人工產生詐騙樣本，同樣到 1：10。

![圖 5](../results/report_figures/fig3_imbalance.png)

**圖 5**　和不處理相比，交叉驗證 PR-AUC 的變化（藍 = 變好，橘 = 變差）。

**表 6a　ULB**

{{imb:ulb}}

**表 6b　Sparkov**

{{imb:sparkov}}

**表 6c　PaySim**

{{imb:paysim}}

**從結果看到什麼**
- **大多沒有幫助。**
  - ULB 的樹模型變化都在誤差範圍內。
  - Sparkov 的 RF 和 XGBoost 用 class weight、SMOTE、ADASYN 小幅變好（+.005～+.012，5 折都變好）。
  - PaySim 依交叉驗證全部變差。
- **Undersampling 對 RF 和 XGBoost 最不利**（ULB 和 Sparkov），對 Sparkov 的 MLP 也是。它丟掉了大部分正常交易：ULB 約 98%、Sparkov 約 94%。例外：ULB 的 LR 和 MLP 用 undersampling 反而是四種方法中最好的。
- **LR 在兩個資料集方向相反**：ULB 變好，Sparkov 大幅變差（class weight −.188）。LR 在 Sparkov 本來就學不好（4.1 節），加重詐騙後，一條直線被拉向詐騙，反而把很多正常的大額或深夜交易排到前面（這是推測，沒有驗證）。
- **MLP 用 SMOTE / ADASYN 在 ULB 變差**（−.057 / −.055）：在 28 維的 PCA 空間裡人工產生的詐騙點不像真的。
- **結論**：維持原本的比例，改用 PR-AUC 評估、再好好選分數線，比調整資料比例有效。
- **PaySim 的特殊情況：交叉驗證變差、test 卻變好**（XGBoost 四種方法都 +.10～+.11）。我們事先規定用交叉驗證決定，所以沒有因此改用重抽樣。我們也檢查了這是不是 test 詐騙比例較高造成的：把 test 的詐騙加權回 train 的比例（0.178%）之後差距還在，而且 test 前後兩半都一樣（表 6d）。所以是模型的排序真的不同，原因還不確定。

**表 6d　PaySim test PR-AUC：調回 train 詐騙比例、分前後兩半**

{{reweight:paysim}}

### 4.3 分數線（門檻）和省錢

比較六種選分數線的規則。除了 test oracle 之外，全部只用 OOF 分數決定：
- **max-F1（合併 OOF）**：把 5 折的預測合在一起，找 F1 最高的分數線（4.1 節用的規則）。
- **max-F1（各折中位數）**：每折各找一條，取中位數。
- **損失最小**：讓總損失最低的分數線。
- **分數 × 金額**：分數乘上金額超過某值就警示，大額交易更容易被擋。
- **固定警示比例 0.5%**：OOF 分數最高的 0.5% 就警示。
- **test oracle**：直接在 test 上找最好的分數線，現實中做不到，只當上限參考。

**表 7a　ULB 的 XGBoost（詐騙總金額 11,596）**

{{thrxgb:ulb}}

**表 7b　Sparkov 的 XGBoost（詐騙總金額 1,133,325）**

{{thrxgb:sparkov}}

**表 7c　PaySim 的 XGBoost**

{{thrxgb:paysim}}

**各模型、各規則的節省率**

**表 8a　ULB**

{{thrall:ulb}}

**表 8b　Sparkov**

{{thrall:sparkov}}

**表 8c　PaySim**

{{thrall:paysim}}

**從結果看到什麼**
- **在 Sparkov，「損失最小」讓 XGBoost 的總損失少一半**（59,268 → 28,447），漏掉的詐騙金額少了約 80%（48,708 → 9,702）。代價是警示數變成約 2 倍（0.38% → 0.67%），所以 F1 從 .922 降到 .712。**F1 高和省最多錢是兩件不同的事。**
- **「分數 × 金額」大多最省錢**，有時甚至超過單一分數線的上限（ULB 的 MLP .839 vs .753）。但這是看過 test 才發現的，所以只列為未來方向。
- **固定警示比例在不同時期會跑掉**：同樣是 OOF 的前 0.5%，到了 test，Sparkov 實際警示 0.34～0.59%，ULB 是 0.15～1.64%。
- **ULB 的分數線很不穩**：XGBoost 各折最好的分數線從 .07 到 .96 都有，因為每折只有 31～84 筆詐騙。Sparkov 就穩很多（.19～.38）。

**審核成本 C_a 改變時（最終 XGBoost，分數線依每個 C_a 重新用 OOF 決定）**

**表 9a　ULB**

{{cost:ulb}}

**表 9b　Sparkov**

{{cost:sparkov}}

**表 9c　PaySim**

{{cost:paysim}}

- **Sparkov 很穩定**：每個 C_a 下，「損失最小」都比 F1 規則省，也和 test oracle 差不到 .004。C_a 越大，警示數越少（5,882 → 2,253），結果也越接近 F1 規則。
- **ULB 不穩定**：C_a 到 20、50 時，「損失最小」反而比 F1 規則差（C_a = 50：.294 vs .413）。我們推測是因為 OOF 只有 273 筆詐騙，損失曲線雜訊太大。這時「分數 × 金額」最穩（.610）。
- **PaySim**：C_a 從 3,600 到 72,000，「損失最小」都比 F1 規則省。

**最好的分數線會隨時間移動**（各折各自的最佳分數線）

**表 10a　ULB**

{{drift:ulb}}

**表 10b　Sparkov**

{{drift:sparkov}}

**表 10c　PaySim**

{{drift:paysim}}

最好的分數線在不同時期差很多，所以實務上要**定期用最近的資料重新調整分數線**。

### 4.4 依時間 vs 打亂順序的交叉驗證（Sparkov）

這是額外的對照實驗：如果把資料打亂再做交叉驗證，會不會把分數估得太好？

**表 11　四種估計方式和 test 的比較（「− test」= 比 test 多估多少）**

{{shuffle:sparkov}}

![圖 6](../results/report_figures/figA2_sparkov_cv_shuffle.png)

**圖 6**　Sparkov：不同交叉驗證方式和 test 的比較。

- **打亂順序會高估**：樹模型和 MLP 多估 .012～.016；依時間的交叉驗證平均和 test 只差 .001。
- **打亂順序也低估了不確定性**：標準差只有 .002～.004，依時間的是 .012～.019，大約小 5 倍。打亂後每一折都來自同一段時間，彼此很像，但跟未來不像。
- **同一張卡同時出現在訓練和驗證的影響很小**：讓同一張卡只出現在同一組，分數只降 .001～.005。
- 在 Sparkov 上偏差不大（約 1.5 個百分點）。可能是因為「過去紀錄」特徵本來就只看過去，而且這份模擬資料隨時間的變化不大。
- **LR 是例外**：每種交叉驗證都高估它的 test 分數 .06～.09。

### 4.5 學習曲線：資料量和「最近的資料」

驗證資料固定是最後一折，訓練資料取 5%～100%，比較兩種取法：
- **隨機**：隨機抽，做 3 次取平均；
- **最近**：取最接近驗證期間的資料，做 1 次。

**表 12a　ULB（驗證 PR-AUC）**

{{lc:ulb}}

**表 12b　Sparkov**

{{lc:sparkov}}

**表 12c　PaySim**

{{lc:paysim}}

![圖 7](../results/report_figures/fig8_sparkov_learning_curves.png)

**圖 7**　Sparkov 學習曲線。

![圖 8](../results/report_figures/fig7_paysim_learning_curves.png)

**圖 8**　PaySim 學習曲線。

- **Sparkov：資料越多越好**，到 100% 都還在上升（XGBoost .929 → .980，MLP .857 → .979）。「最近」和「隨機」差不多（差 ≤ .02），代表資料隨時間變化不大，資料量比較重要。LR 的曲線是平的（約 .60），而且訓練分數 ≈ 驗證分數，代表模型太簡單。
- **ULB**：RF、XGBoost、MLP 隨資料量上升，LR 是平的。50% 時「最近」比「隨機」好，但驗證資料只有 33 筆詐騙，最近 10% 的資料也只有 5 筆詐騙，證據很弱。
- **PaySim：舊資料反而有害**。訓練量 10% 以上時，「最近」都比「隨機」好；只用最近 25～50% 的資料，比用全部資料還好（XGBoost .483 vs .428，MLP .490 vs .417）。這代表資料隨時間變了很多。限制：只有一段驗證期間，「最近」也只做了一次。

### 4.6 最終模型

規則是事先定好的：每個資料集選交叉驗證最好的模型（三個都是 XGBoost），不調整比例，分數線用「損失最小」。重新訓練後，test 分數和 4.1 節完全一樣（差異 = 0）。

**表 13　最終模型的 test 結果**

| 資料集 | PR-AUC | ROC-AUC | 分數線 | 警示數（比例） | 抓到 / 誤報 / 漏掉 | Precision | Recall | F1 | MCC | 節省率（F1 規則） |
|---|---|---|---|---|---|---|---|---|---|---|
| ULB | .778 | .978 | .2305 | 77（0.10%） | 68 / 9 / 29 | .883 | .701 | .782 | .787 | .712（.712） |
| Sparkov | .968 | .999 | .0031 | 3,749（0.67%） | 2,098 / 1,651 / 47 | .560 | .978 | .712 | .739 | .975（.948） |
| PaySim | .414 | .942 | .0330 | 8,262（1.50%） | 2,605 / 5,657 / 1,653 | .315 | .612 | .416 | .433 | .852（.685） |

**哪些特徵最重要**（依「把這個特徵打亂後 PR-AUC 掉多少」排序，取前 10 名）

**表 14a　ULB**

{{imp:ulb}}

**表 14b　Sparkov**（類別的 one-hot 欄位合併計算；小時和它的 sin / cos 合併成一組）

{{imp:sparkov}}

**表 14c　PaySim**

{{imp:paysim}}

![圖 9](../results/report_figures/fig6_sparkov_shap.png){width=5}

**圖 9**　Sparkov 的 SHAP 圖。每個點是一筆交易，越往右越像詐騙。

![圖 10](../results/report_figures/figA3_paysim_shap.png){width=5}

**圖 10**　PaySim 的 SHAP 圖。

- **Sparkov**
  - 最重要的是金額，其次是類別、過去 24 小時消費和小時。8 個「過去紀錄」特徵佔了約 40% 的 SHAP。
  - 金額大、過去 24 小時刷很多、深夜、金額遠大於這張卡的平均，都讓分數變高。
  - 過去 24 小時或 7 天交易「次數」多反而偏向正常：很多筆小額消費是正常的，詐騙則是少數幾筆大額。
- **ULB**：V14 最重要（詐騙交易的 SHAP 5.96，佔 gain 的 77%），其次是 V7、V4、V12。欄位經過 PCA，沒辦法解讀意義。
- **PaySim**：小時、金額、是不是 TRANSFER 最重要。7 個收款帳戶特徵佔了約一半的 SHAP（隨機交易 52%，詐騙 45%）。

### 4.7 案例分析：抓到、誤報、漏掉

**表 15a　ULB**

{{cell:ulb}}

**表 15b　Sparkov**

{{cell:sparkov}}

**表 15c　PaySim**

{{cell:paysim}}

- **Sparkov**
  - **抓到的詐騙**：大金額（中位數 404，是這張卡平均的 5.5 倍），85% 在深夜，多在 shopping_net / grocery_pos，前 24 小時已經刷了很多（中位數 1,834）。
  - **誤報**：大多是深夜、前 24 小時刷得比平常多的小額正常消費（中位數 25.7），看起來有點像詐騙。每筆只花 5 元審核成本，所以「損失最小」規則故意接受它們。不過也有 25% 的誤報金額 > 500。
  - **漏掉的 47 筆**：大多是小額、白天、不常有詐騙的類別（travel、personal_care）。**34% 是這張卡的第一筆詐騙**（抓到的只有 9%）：還沒有「突然刷很多」的跡象，過去紀錄特徵派不上用場。
  - **金額最大的 10 筆漏網之魚**（586～1,054，是這張卡平均的 9～16 倍）有兩種：
    1. 最大的 5 筆是「安靜的卡突然一筆大額」：前 24 小時幾乎沒刷，其中 4 筆是該卡第一筆詐騙，3 筆在白天；
    2. 另外 5 筆在深夜，但類別（misc_net 等）讓模型以為是正常的。

    「分數 × 金額」規則可以抓到其中 4 筆。
- **PaySim**
  - 抓到的是夜間大額（中位數 94.5 萬，48% 超過 100 萬）。
  - 漏掉的金額（中位數 24.3 萬）接近一般正常轉帳，而且只有 5% 在凌晨 0～7 時（抓到的有 53%）。金額最大的 10 筆漏網之魚都是白天轉給新帳戶的 1,000 萬 TRANSFER。
  - 99% 的交易，收款帳戶之前沒收過詐騙的錢，所以帳戶的詐騙紀錄幫不上忙。
- **ULB**：漏掉的詐騙跟金額無關，而是缺少 V14 的詐騙訊號（V14 平均 SHAP：漏掉 1.44、抓到 7.71）。

### 4.8 特徵消融：拿掉「過去紀錄」、加回餘額欄位

同樣的流程，只改特徵：拿掉自己做的「過去紀錄」特徵；在 PaySim 也試了把被禁用的餘額欄位加回去。

**表 16a　Sparkov**

{{abl:sparkov}}

**表 16b　PaySim**

{{abl:paysim}}

![圖 11](../results/report_figures/fig4_threshold_features.png)

**圖 11**　(a) 不同分數線規則的節省率；(b) 特徵消融後交叉驗證 PR-AUC 的變化。

- **「過去紀錄」很有用**：拿掉後交叉驗證 5 折全部變差。Sparkov 的強模型掉 .06～.07（test 掉 .08～.09），LR 掉更多；PaySim 掉 .08～.09。
- **Sparkov 就算拿掉也還有 .87～.89**，比所有 ULB 模型都高。所以兩件事都成立：模擬的詐騙本來就簡單，「過去紀錄」又再加分。拿掉之後三個強模型幾乎一樣，代表 XGBoost 領先的原因之一，是它最會利用這些特徵。
- **PaySim 的 test 結果不一致**（RF 反而 +.085），但交叉驗證涵蓋 5 個時期，比較可靠；test 只是一個詐騙比例不同的時期。
- **餘額欄位等於答案**：加回去後交叉驗證跳到 .82～1.00，test 的 XGBoost 和 RF 都是 1.000。這證明排除它們是對的。

### 4.9 Stacking：把模型合起來會更好嗎？

做法：把 XGBoost、MLP、Autoencoder 的 OOF 分數，再丟給一個 LR 學怎麼合併。用依時間的方式評估：用第 1～k 折訓練，在第 k+1 折驗證（第 2～5 折）。
- 對照組：
  - 只用 XGBoost + MLP；
  - 用全部 11 個模型；
  - 直接平均（不訓練）。
- Test 差距的 95% 信賴區間用 bootstrap 計算：Sparkov 以卡片為單位，PaySim 以收款帳戶為單位，ULB 以交易為單位。

**表 17a　ULB**

{{stack:ulb}}

**表 17b　Sparkov**

{{stack:sparkov}}

**表 17c　PaySim**

{{stack:paysim}}

> 注意：表 17 的 XGBoost 列和表 13 的最終模型，分數線不一樣（例如 Sparkov 3,697 vs 3,749 筆警示，PaySim 5,942 vs 8,262 筆）。原因是 stacking 的評估只用第 2～5 折的 OOF 分數來定分數線（為了和 stacking 模型用同樣的資料），最終模型則用第 1～5 折。兩者的 test PR-AUC 完全一樣。

![圖 12](../results/report_figures/figA1_stacking.png)

**圖 12**　Stacking 和 XGBoost 的比較。

- **Sparkov：小幅但穩定地變好。** 4 折都比 XGBoost 好，test +.008（信賴區間不含 0）。同樣用「損失最小」規則時，誤報少了約 440 筆（−28%），還多抓 8 筆。進步來自合併 XGBoost 和 MLP；Autoencoder 的權重接近 0。直接平均反而比 XGBoost 差，因為很弱的 Autoencoder 也拿到一樣的權重。
- **ULB：沒有穩定的進步。** 只有 2/4 折比較好，test 的進步只到 MLP 單獨的水準。表 17a 的信賴區間雖然不含 0，但它只反映 test 抽樣的雜訊（97 筆詐騙），沒有反映不同時期之間的不穩定，所以我們以交叉驗證為準。這裡 Autoencoder 拿到不小的權重（+0.44），但 C 的各個選項分數幾乎一樣，輸入的分數又彼此相關，所以個別權重不穩定。
- **PaySim：交叉驗證反而比較差**（.374 vs .392）。test 雖然 +.013，但在分數線下抓到的反而比較少，也比較不省錢。
- **結論**：只有 Sparkov 值得考慮，代價是要同時維護兩個模型。最終模型維持 XGBoost。

### 4.10 PaySim 第 4 折為什麼崩盤

- 第 4 折（第 254–306 小時）的第 304–305 小時（下午 4～5 點），出現一批金額特別大的**正常** TRANSFER。
  - 金額中位數 428 萬；同一折其他時段是 40.6 萬，整個 train 期間是 48.2 萬。
  - 每小時約 3,500 筆。
- 模型學到「大金額 = 詐騙」，就把這些正常交易排到最前面：RF 分數最高的 2,000 筆中，有 1,727 筆是這兩個小時的誤報。
- XGBoost 比較不受影響（.348），這也是它在 PaySim 最穩定的原因。

（細節：`results/diagnostics/paysim/diagnostics.md`）

## 5. 討論

### 5.1 為什麼樹模型（尤其 XGBoost）最好？

這裡的「最好」是指交叉驗證：三個資料集都是 XGBoost 第一。test 上前幾名的差距多在誤差內，ULB 和 PaySim 的 test 最高分分別是 MLP（.798）和 AdaBoost（.458）。

- **詐騙通常是「幾個條件同時成立」**：金額大、在深夜、在特定類別、過去 24 小時突然刷很多（圖 9）。
  - 樹模型一層一層問「金額大嗎？是深夜嗎？是網購嗎？」，天生適合抓這種組合，也不怕金額有極端大的值。
  - 在 PaySim 資料突然變化的第 4 折，XGBoost 也是最穩定的（.348，其他模型多在 .03～.17）。我們沒有找到確切原因：同樣是 boosting 的 AdaBoost 掉到 .100，所以不能只用「boosting 會修正錯誤」來解釋。
- **MLP 緊追在後**：在 ULB 的 PCA 連續數值上表現很好（test .798）。

### 5.2 為什麼其他演算法比較差？

- **LR 只能畫一條直線。**
  - ULB 的 V14 等欄位單一方向就分得開（.725），但 Sparkov 的組合條件分不開（.529）。
  - 我們在 Sparkov 第 5 折驗證過：讓 LR 學曲線（spline）後，從 .618 升到 .846；再加上「類別 × 數值」的組合，升到 .945（XGBoost .980）。
  - 所以 LR 分數低是模型太簡單，不是資料處理出錯。
- **Naive Bayes** 假設特徵獨立、而且是常態分布，在這裡都不成立。它的機率常常直接變成 1.0，排序能力很差。
- **KNN、SVM** 靠距離判斷，在 ULB 這種 PCA 空間還可以，但跑不動大資料。單一棵 **Decision Tree** 容易因為資料小小不同就變很多。
- **非監督方法**找的是「少見的交易」，但詐騙在這些特徵上並不少見：正常的大額消費、大額轉帳也很多。有標籤可以學時，應該用監督式學習。

### 5.3 為什麼三個資料集難度不同？

- **Sparkov（.97）**：模擬資料的規律性高，又能做消費習慣特徵。
- **ULB（.80）**：欄位看不懂、只有 2 天、詐騙少，所以分數的誤差大。
- **PaySim（.39）**：不用餘額後只剩金額、時間和收款帳戶紀錄，而且 99% 的交易，其收款帳戶以前沒收過詐騙的錢。用了餘額欄位就會接近 1.0。

### 5.4 資料會隨時間改變

- 打亂順序的交叉驗證會高估分數、低估誤差。
- PaySim 的舊資料反而有害，第 4 折也因為一批異常的正常交易而崩盤。
- 最好的分數線、固定警示比例的實際警示量，都會隨時間移動。
- **建議**
  - 定期（例如每月，或警示量明顯改變時）用最近的資料重新調整分數線，並和審核團隊確認 C_a。
  - 考慮只用最近一段時間的資料重新訓練。

## 6. 限制、未來方向和事後觀察

**限制**
- 三個資料集有兩個是模擬資料。
- C_a 是假設值。
- ULB 的詐騙太少，test 分數誤差大：例如 SVM 的 test PR-AUC，bootstrap 95% 區間是 .704～.852。
- 部分模型因為速度限制只用了部分訓練資料：SVM 在三個資料集都只用 5 萬筆；KNN、AdaBoost、Autoencoder 在 Sparkov 和 PaySim 只用 20～30 萬筆（ULB 全部使用）。
- MLP 最多訓練 30 輪，有些情況訓練到上限才停。

**未來方向**
- **第一筆詐騙很難抓**：Sparkov 漏掉的詐騙有 34% 是該卡第一筆。可以加入不需要該卡過去詐騙紀錄的特徵（例如商家或裝置層級），或另外為「第一筆異常交易」建立模型。
- **「分數 × 金額」規則**：在更長的時間上驗證後再考慮採用。
- **只用最近的資料訓練**（PaySim）。

**看過 test 之後才發現的事（沒有因此改變任何決定）**
- PaySim 的切分方式，是看過整個月的交易量後才決定的（只用筆數，沒有用標籤）。
- 「分數 × 金額」規則在 test 上比較省錢。
- PaySim 的重抽樣在交叉驗證變差、在 test 變好（不是比例造成的，原因待查）。
- PaySim 只用最近的資料訓練效果較好。
- 4.3 節各分數線規則的比較是在 test 上做的，只能當事後確認，不是選規則的依據。最終規則是事先依「符合省錢目標」決定的。

## 參考資料

**資料集**
1. ULB Credit Card Fraud Detection. https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud ；A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification," IEEE SSCI, 2015.
2. Sparkov credit card transactions（K. Shenoy 整理）. https://www.kaggle.com/datasets/kartik2112/fraud-detection ；產生器：B. Harris, Sparkov Data Generation, https://github.com/namebrandon/Sparkov_Data_Generation
3. PaySim. https://www.kaggle.com/datasets/ealaxi/paysim1 ；E. A. Lopez-Rojas, A. Elmir, S. Axelsson, "PaySim: A Financial Mobile Money Simulator for Fraud Detection," EMSS, 2016.

**方法**

4. T. Chen, C. Guestrin, "XGBoost: A Scalable Tree Boosting System," KDD, 2016.
5. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR 12, 2011.
6. G. Lemaître, F. Nogueira, C. K. Aridas, "Imbalanced-learn," JMLR 18, 2017.
7. N. V. Chawla et al., "SMOTE: Synthetic Minority Over-sampling Technique," JAIR 16, 2002；H. He et al., "ADASYN," IJCNN, 2008.
8. F. T. Liu, K. M. Ting, Z.-H. Zhou, "Isolation Forest," ICDM, 2008.
9. S. M. Lundberg, S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," NeurIPS, 2017.
10. T. Saito, M. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," PLoS ONE, 2015.

程式碼：https://github.com/YOYU001/Credit-Card-Fraud-Detection_Data-mining-Algorithm-comparison
