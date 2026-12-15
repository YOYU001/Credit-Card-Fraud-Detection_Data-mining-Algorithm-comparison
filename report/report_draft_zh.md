# 信用卡詐騙偵測：11 種資料探勘演算法在三個不平衡、依時間排序的交易資料集上的比較

ECE 50836 Introduction to Data Mining（Fall 2026）期末專題　｜　作者：〔姓名 / 學號〕

> 中文草稿。正文（第 1～4 節）預計排版後 4 頁內；參考資料、AI 使用聲明、附錄不計入頁數。
> 所有數字都可在 `results/` 找到來源檔，圖檔集中在 `results/report_figures/`。

---

## 1. 實驗目的

**問題與影響。** 信用卡與行動支付詐騙每年造成大量金錢損失。銀行必須在交易發生時即時判斷要不要攔截或人工審核：漏掉詐騙，損失的是整筆金額；誤報太多，則浪費審核人力，也影響正常客戶。如果能用歷史交易資料自動、準確地排序可疑交易，就能在相同審核量下攔下更多詐騙金額。

**問題定義（Formulation）。** 本專題把它定義為**極度不平衡的二元分類**問題，另外以**異常偵測**（只用正常交易訓練）作為對照組：

- **輸入**：一筆交易的特徵向量，包括金額、時間，以及只用「該筆之前」的資料算出的帳戶歷史特徵。
- **輸出**：詐騙分數 s ∈ [0, 1]，再經過門檻 t 得到「警示 / 放行」的決策。
- **目標**：在不使用任何未來資料的前提下，(1) 讓詐騙排在前面（PR-AUC 高）；(2) 選出讓總成本最低的門檻。

**本研究要回答的問題**
1. 在三個性質不同的資料集上，11 種演算法哪個最好？為什麼？好壞跟資料本身有什麼關係？
2. 這類資料有類別極度不平衡、時間漂移、特徵資訊有限三大挑戰，哪些進階方法真的有幫助？

---

## 2. 實驗方法與材料

### 2.1 資料集

使用三個公開資料集：一個真實（已匿名化），兩個模擬。三者的特性刻意不同。

**表 1　三個資料集的來源與統計**

| | ULB Credit Card Fraud | Sparkov（模擬） | PaySim（模擬） |
|---|---|---|---|
| 連結 | [kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | [kaggle.com/datasets/kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) | [kaggle.com/datasets/ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1) |
| 性質 | 歐洲持卡人 2013 年 9 月的真實交易 | Sparkov 產生器模擬的美國信用卡交易 | 依非洲某行動支付服務真實紀錄校準的模擬資料 |
| 期間 | 2 天 | 2019-01 至 2020-12（官方 train / test 檔） | 30 天（743 個小時 step） |
| 筆數 / 詐騙數（比例） | 284,807 / 492（0.173%） | 1,852,394 / 9,651（0.521%） | 6,362,620 / 8,213（0.129%）；建模只用 TRANSFER + CASH_OUT：2,770,409 / 8,213（0.297%） |
| Train / Test 詐騙比例 | 0.179% / 0.132% | 0.579% / 0.386% | 0.178% / 0.771% |
| 原始特徵 | `Time`、`Amount`、V1–V28（PCA 匿名化） | 金額、類別、時間、持卡人、商家、位置等可讀欄位 | 交易類型、金額、帳戶 ID、交易前後餘額 |
| 主要特色 | 真實資料、無法解讀；詐騙極少（test 只有 97 筆） | 可讀特徵，可做每張卡的行為特徵；詐騙集中在深夜與網購類別 | 餘額欄位幾乎直接洩漏答案（見 2.2）；後半段正常交易量驟減，漂移明顯 |

### 2.2 前處理與特徵工程

- **ULB（32 個特徵）**
  - V1–V28；`log_amount` = log(1 + Amount)；由 `Time` 算出相對小時 `hour` 及其 sin / cos。
  - 先刪除 1,081 筆完全重複的列，避免同一筆資料同時出現在訓練與驗證 fold。
- **Sparkov（17 個數值特徵 + 1 個類別特徵）**
  - 交易本身：`log_amt`、小時（含 sin / cos）、星期、`category`（14 類，one-hot）。
  - 持卡人：年齡、性別、城市人口、持卡人與商家的距離。
  - **每張卡的歷史特徵（8 個）**：前 1 小時、24 小時、7 天的交易次數；前 24 小時消費總額；該卡過去平均金額；本筆與過去平均的比值；距上一筆的時間；是否為該卡第一筆交易。
  - 時間欄位使用 `trans_date_trans_time`。EDA 發現 `unix_time` 與交易時間有 2556～2557 天的位移，且在同一張卡內會時間倒退，所以不使用。
- **PaySim（12 個特徵）**
  - `log_amount`、`is_transfer`、小時（step mod 24，含 sin / cos）。
  - **收款帳戶歷史特徵（7 個）**：只用更早的 step 計算，例如是否為新收款帳戶、過去 24 小時收款次數與金額、距上次收款的時間。
  - **刻意不使用四個餘額欄位**：資料集說明指出，被偵測到的詐騙交易會被取消，餘額因此帶有答案資訊。實測 99.5% 的詐騙「轉出金額 = 原帳戶全部餘額」，正常交易只有 9.5%。
  - `isFlaggedFraud` 是模擬器自己的規則，也一併刪除。
- **防止未來資訊洩漏（Sparkov、PaySim 都適用）**
  - 歷史特徵只用**嚴格更早**的交易計算（`shift(1)`、`rolling(closed="left")`），同一秒或同一 step 的交易不算「過去」。
  - 從不使用標籤，例如沒有「過去詐騙次數」這種特徵。
  - 用自動檢查程式驗證：(a) 抽樣後只用更早的資料重算，結果必須完全一致；(b) 竄改未來資料後，過去的特徵必須不變。檢查全部通過；故意加入的洩漏也能被抓出來。
- 標準化、one-hot 以外的轉換與重抽樣，全部放在 `imblearn` Pipeline 裡面，只在訓練 fold 上 fit。

### 2.3 演算法

監督式 9 種、非監督式 2 種，最後再加 stacking。所有模型都使用 scikit-learn、imbalanced-learn、XGBoost 實作，`random_state = 42`。

**表 2　演算法、固定設定與搜尋網格（選定值：ULB / Sparkov / PaySim）**

| 演算法 | 固定設定 | 搜尋網格 | 選定值 |
|---|---|---|---|
| Logistic Regression（LR） | 標準化、L2、lbfgs | C ∈ {0.01, 1} | 0.01 / 1 / 1 |
| Naive Bayes（Gaussian） | — | var_smoothing ∈ {1e-9, 1e-3} | 1e-3 / 1e-9 / 1e-9 |
| KNN | 標準化、距離加權；大資料訓練上限 20 萬筆 | k ∈ {5, 25} | 25 / 25 / 5 |
| Decision Tree | min_samples_leaf = 20 | max_depth ∈ {6, 12, 20} | 6 / 20 / 12 |
| SVM（RBF） | 標準化；訓練上限 5 萬筆（SVM 無法擴展到百萬筆） | C ∈ {0.1, 1} | 1 / 1 / 1 |
| Random Forest | 200 棵樹、max_features = sqrt | min_samples_leaf ∈ {1, 10} | 1 / 1 / 10 |
| AdaBoost | 200 回合、learning rate 0.5；大資料訓練上限 30 萬筆 | 弱學習器深度 ∈ {1, 3} | 3 / 3 / 3 |
| XGBoost | 300 棵樹、learning rate 0.1、subsample 與 colsample 皆 0.8 | max_depth ∈ {4, 8} | 8 / 8 / 4 |
| MLP | 標準化、(64, 32)、batch 1024、最多 30 epoch | alpha ∈ {1e-4, 1e-2} | 1e-2 / 1e-2 / 1e-4 |
| Isolation Forest（非監督） | 200 棵樹；不使用標籤 | max_samples ∈ {256, 4096} | 4096 / 256 / 4096 |
| Autoencoder（非監督） | MLPRegressor (16, b, 16)，**只用正常交易訓練**，以重建誤差當分數；大資料訓練上限 30 萬筆 | bottleneck b ∈ {4, 8} | 8 / 8 / 8 |
| Stacking | 用 XGBoost + MLP + Autoencoder 的 out-of-fold 分數，訓練 LR meta model | meta 的 C ∈ {0.01, 0.1, 1, 10} | — |

> 訓練筆數上限只在大資料上啟用，隨機抽樣並保留原本的詐騙比例；驗證與測試資料一律全部評分。

### 2.4 評估方法

![圖 1 評估流程](../results/report_figures/fig1_protocol.png)

**圖 1**　三個資料集使用相同的評估流程。外層依時間切分，內層使用 TimeSeriesSplit，驗證區塊永遠在訓練資料之後。

1. **外層依時間切分**
   - ULB：前 80% 的時間為 train，後 20% 為 test。
   - Sparkov：使用官方的 train / test 檔（以 2020-06-21 為界）。
   - PaySim：在累積到 80% 筆數的 step 354 之後切開。不用 80% 時間切分，是因為 step 400 之後正常交易幾乎消失（圖 5），那樣切的話 test 只剩 5 萬筆、詐騙比例 3.2%。
   - **Test 只在所有選擇都決定之後評分一次。**
2. **內層 `TimeSeriesSplit(5)`**
   - 驗證區塊永遠在訓練資料之後，所以不打亂資料順序。
   - 每個驗證 fold 至少有 31 筆詐騙。
   - 回報 fold 平均 ± 標準差。
3. **選模型**：依 CV 的平均 PR-AUC 選出最佳參數組合，再用完整 train 重新訓練。
4. **類別不平衡**：基準模型使用自然比例。class weight、undersampling、SMOTE、ADASYN（1:10）只放在 Pipeline 的訓練端；驗證與測試資料維持自然比例。
5. **門檻只在 out-of-fold（OOF）分數上決定**，有兩種規則：
   - (a) 讓 F1 最大的門檻；
   - (b) **成本最低的門檻**：漏掉一筆詐騙的成本等於其金額，每次警示的審核成本為 C_a。
     - 節省率（savings）= 1 − 總成本 / 詐騙總金額。
     - 信用卡資料 C_a = 5（事先假設，另做 1～50 的敏感度分析）。
     - PaySim 的金額約為卡片交易的 3,600 倍，所以 C_a = 5 × 3,600 = 18,000，在看到任何 PaySim 門檻結果之前就已固定。
6. **指標**
   - 主要指標為 **PR-AUC**，與 no-skill 基準（= 詐騙比例）一起回報。
   - 其他指標：ROC-AUC、Precision、Recall、F1、MCC、混淆矩陣、成本。
   - Accuracy 只用來說明它在這類資料上會誤導。

---

## 3. 實驗結果

### 3.1 11 種演算法的比較

![圖 2 演算法比較](../results/report_figures/fig2_algorithms.png)

**圖 2**　黑點為 CV PR-AUC（平均 ± 標準差，用於選模型），綠色菱形為 test PR-AUC（只評一次）。灰底是非監督式方法。

**表 3　PR-AUC：CV 平均 ± 標準差 → test（粗體 = 各資料集 CV 最高）**

| 演算法 | ULB | Sparkov | PaySim |
|---|---|---|---|
| **XGBoost** | **.796 ± .043** → .778 | **.970 ± .012** → .968 | **.388 ± .030** → .414 |
| MLP | .767 ± .051 → .798 | .965 ± .014 → .964 | .365 ± .111 → .442 |
| Random Forest | .775 ± .047 → .794 | .951 ± .019 → .950 | .309 ± .153 → .297 |
| AdaBoost | .784 ± .052 → .765 | .938 ± .016 → .927 | .265 ± .096 → .458 |
| Decision Tree | .696 ± .067 → .626 | .864 ± .042 → .867 | .251 ± .130 → .258 |
| SVM（RBF，5 萬筆） | .647 ± .086 → .757 ± .008* | .853 ± .033 → .825 | .264 ± .084 → .347 |
| KNN | .707 ± .027 → .777 | .789 ± .031 → .760 | .166 ± .084 → .301 |
| Logistic Regression | .701 ± .093 → .725 | .593 ± .042 → .529 | .140 ± .051 → .324 |
| Naive Bayes | .062 ± .032 → .050 | .309 ± .049 → .254 | .028 ± .015 → .127 |
| Isolation Forest | .172 ± .178 → .068 | .297 ± .073 → .230 | .076 ± .021 → .256 |
| Autoencoder | .175 ± .193 → .090 | .263 ± .052 → .208 | .028 ± .017 → .017 |
| Test no-skill（= 詐騙比例） | .0013 | .0039 | .0077 |

\* SVM 在 ULB 上用 10 組不同的 5 萬筆子樣本重新訓練，test 為 .757 ± .008（單次執行為 .781）。

**觀察**
- **XGBoost 在三個資料集的 CV 都是第一**，在 PaySim 也是 fold 間最穩定的（std .030）。依「用 CV 選模型」的規則，三個資料集的最終模型都是 XGBoost。
- 樹的集成模型（XGBoost、RF、AdaBoost）和 MLP 一直排在前段；LR、NB 與兩個非監督式方法排在後段。
- **ULB 前 6 名的 test 只差 .033**，小於 CV 標準差（.03～.09），而且 test 只有 97 筆詐騙，所以沒有明確的贏家。
- **三個資料集的難度差很多**：Sparkov 接近 .97，ULB 約 .80，PaySim（不用餘額欄位）只有 .39。
- **PaySim 的 CV 與 test 不能直接比較**：test 的詐騙比例是 train 的 4 倍（.77% vs .18%），no-skill 基準不同。
- **ROC-AUC 與 Accuracy 會誤導**：ULB 上的 Naive Bayes ROC-AUC 為 .962，但 PR-AUC 只有 .050；所有模型的 Accuracy 都 ≥ .98。

### 3.2 最終模型與成本導向門檻

**表 4　最終模型（XGBoost、自然比例、OOF 上成本最低的門檻）的 test 結果**

| 資料集 | PR-AUC | 門檻 | 警示數（比例） | TP / FP / FN | Precision | Recall | F1 | MCC | Savings（max-F1 規則） |
|---|---|---|---|---|---|---|---|---|---|
| ULB | .778 | .2305 | 77（0.10%） | 68 / 9 / 29 | .883 | .701 | .782 | .787 | .712（.712） |
| Sparkov | .968 | .0031 | 3,749（0.67%） | 2,098 / 1,651 / 47 | .560 | .978 | .712 | .739 | **.975**（.948） |
| PaySim | .414 | .0330 | 8,262（1.50%） | 2,605 / 5,657 / 1,653 | .315 | .612 | .416 | .433 | **.852**（.685） |

![圖 4 門檻規則與特徵消融](../results/report_figures/fig4_threshold_features.png)

**圖 4**　(a) 最終 XGBoost 在 test 上不同門檻規則的節省率；「test oracle」是直接在 test 上找最佳門檻，只作為上限參考。(b) 特徵消融：拿掉歷史特徵，或加回 PaySim 被禁用的餘額欄位之後，CV PR-AUC 的變化。

- **成本門檻在 Sparkov 讓總成本減半**（59,268 → 28,447），漏掉的詐騙金額少了約 80%。代價是警示數增加為約 2 倍，F1 因此從 .922 降到 .712。F1 和金錢是不同的目標。
- **PaySim** 的 savings 從 .685 提高到 .852。**ULB** 兩種規則剛好選到相同的 77 筆警示。
- 「金額感知」規則（分數 × 金額 ≥ t）在三個資料集的 test 上都更好（圖 4a 黃色）。但這是看過 test 之後才觀察到的，所以只列為未來方向，最終模型不改用它。

### 3.3 進階分析：處理資料的挑戰

**表 5　資料挑戰、對應方法與結果**

| 挑戰 | 方法 | 結果 |
|---|---|---|
| 類別極度不平衡（0.13～0.5%） | class weight、undersampling、SMOTE、ADASYN（只作用在訓練端） | 依 CV **沒有一致的好處**（圖 3）。只有 Sparkov 的 RF / XGBoost 有小而一致的提升（+.005～+.012，5/5 folds）。PaySim 全部變差；undersampling 通常最差。改用 PR-AUC 和門檻來處理不平衡更有效。 |
| 錯誤成本不對稱 | 在 OOF 上選成本最低的門檻 | Savings 提升：Sparkov .948 → .975、PaySim .685 → .852（表 4） |
| 特徵資訊有限 | 每張卡 / 每個收款帳戶的歷史特徵（無洩漏） | 拿掉後 CV 在 5/5 folds 全部下降：Sparkov −.06～−.07（LR −.17）、PaySim −.08～−.09（圖 4b） |
| 資料洩漏 | PaySim 禁用餘額欄位；做洩漏實驗 | 加回餘額後 CV 跳到 .82～1.00（XGBoost .997），證明這些欄位等於洩漏答案 |
| 時間漂移 | 依時間 CV vs 打亂 CV；學習曲線（最近資料 vs 隨機資料）；門檻漂移 | 打亂 CV 高估 Sparkov 1.2～1.6 個百分點，std 低估約 5 倍；PaySim 只用最近 25～50% 的資料反而比全部好（XGBoost .483 vs .428）；最佳門檻在各期間間移動 |
| 單一模型的上限 | Stacking（XGBoost + MLP + AE 的 OOF 分數 → LR） | Sparkov 小但一致的提升（test +.008，以卡片為群集的 bootstrap CI [.005, .010]；在相同門檻下誤報少 28%）；ULB 與 PaySim 沒有可靠的提升，所以最終模型仍是 XGBoost |

![圖 3 不平衡處理](../results/report_figures/fig3_imbalance.png)

**圖 3**　四種不平衡處理方法相對於自然比例的 CV PR-AUC 變化。藍色代表變好，橘色代表變差。

---

## 4. 討論

### 4.1 為什麼樹的集成模型最好？跟資料有什麼關係？

- **詐騙的訊號是非線性的交互作用。**
  - SHAP（圖 6）顯示，Sparkov 的典型詐騙是「大金額 × 深夜 × 特定類別（shopping_net、grocery_pos）× 過去 24 小時消費暴增」。
  - 樹模型天生會切出這種「條件組合」。它也不受金額長尾分布和特徵尺度的影響，所以 XGBoost、RF 排在最前面。
  - XGBoost 的 boosting 會一步步修正難分的詐騙，PaySim fold 4 的情況也顯示它最穩定（見 4.3）。
- **MLP 緊追在後，在 ULB 的 test 甚至最高（.798）。** ULB 的 V1–V28 是連續、已去相關的 PCA 成分，適合神經網路平滑的決策邊界。
- **LR 的表現取決於資料是否接近線性可分。**
  - ULB 的 PCA 空間中，V14、V17、V12 單一方向就有很強的鑑別力，所以 LR 有 .725。
  - Sparkov 的訊號是非線性的，LR 只有 .529。
  - 我們在 Sparkov 的 fold 5 驗證過：加入 spline 後 LR 從 .618 升到 .846，再加入「類別 × 數值」交互項升到 .945（XGBoost .980）。這證明 LR 是**欠擬合（high bias）**，不是前處理出錯。學習曲線也一致：LR 的 train ≈ validation，曲線是平的。
- **Naive Bayes 最差**：特徵獨立與高斯分布的假設都不成立（金額長尾、歷史特徵彼此高度相關），機率會飽和在 1.0，所以排序能力差。
- **KNN、SVM 依賴距離**：在 ULB 的 PCA 稠密空間還可以，但必須抽樣（SVM 只用 5 萬筆），在百萬筆的 Sparkov 和 PaySim 落後。單棵 Decision Tree 的變異大，在詐騙很少的 ULB 尤其不穩。
- **非監督式方法（Isolation Forest、Autoencoder）在三個資料集都失敗**（PR-AUC ≤ .30）。
  - 它們偵測的是「罕見」，而詐騙在這些特徵空間裡並不罕見。例如 Sparkov 的詐騙金額雖然大，但許多正常交易也一樣大；PaySim 的詐騙金額大，但正常的大額轉帳更多。
  - 結論：**有標籤時應該用監督式學習**；異常偵測只適合沒有標籤的冷啟動情境。

### 4.2 為什麼三個資料集的難度差這麼多？

- **Sparkov（.97）最容易**：模擬器產生的詐騙模式規則性高，又有可讀欄位可做每張卡的行為特徵。即使拿掉歷史特徵仍有 .87～.89，歷史特徵再加上 7～9 個百分點。
- **ULB（.80）中等**：真實資料，但只有 2 天、test 只有 97 筆詐騙，PCA 也讓我們無法自行設計特徵。fold 間的標準差大（.04～.09），模型之間的差距在誤差範圍內。
- **PaySim（.39）最難**：
  - 禁用餘額欄位後，只剩金額、時間、交易類型和收款帳戶歷史。
  - 99% 的交易所屬的收款帳戶「之前沒有任何詐騙紀錄」，所以帳戶層級的歷史訊號有限。
  - 洩漏實驗顯示，若使用餘額欄位，PR-AUC 會變成 ≈ 1.0。所以排除它們是正確的決定。

### 4.3 時間漂移：依時間評估的必要性

- **打亂順序的 CV 過度樂觀。** 在 Sparkov 上，打亂的 CV 高估 test 約 1.5 個百分點，而依時間 CV 的平均與 test 只差 .001；打亂 CV 的標準差也小了約 5 倍。
- **PaySim 有明顯漂移**（圖 5）。step 400 之後正常交易量驟減，test 期間的詐騙比例變成 4 倍。
  - CV fold 4 在 step 304–305 有一批金額特別大的正常 TRANSFER（中位數 428 萬，整個 train 期間是 48 萬）。
  - 這些交易搶走了大部分模型的高分名額，RF 降到 .037，XGBoost 仍有 .348。
- **舊資料可能有害。** PaySim 學習曲線（圖 7）顯示，只用最近 25～50% 的資料比用全部資料更好，「最近」也在 10% 以上的每個訓練量都勝過「隨機」。
- **建議**：定期（例如每月，或警示率偏離目標時）用最近已標記的資料**重新校準門檻**，並考慮用滑動視窗重新訓練。

### 4.4 案例分析（TP / TN / FP / FN）

- **Sparkov**
  - **TP**：大金額（中位數 404，約為該卡平均的 5.5 倍），85% 發生在 22–04 時。
  - **FP**：多為深夜、前 24 小時消費偏高的小額正常交易，形態部分像詐騙。每筆誤報只花 C_a = 5，成本門檻是刻意接受它們。
  - **FN**（47 筆）：多為白天、低風險類別，而且 **34% 是該卡的第一筆詐騙**（TP 只有 9%）。這時還沒有「暴增」可以看，歷史特徵沒有訊號，這是本方法的主要限制。
- **PaySim**
  - TP 是夜間的大額交易（中位數 94.5 萬）。
  - FN 的金額（中位數 24.3 萬）接近一般正常交易，而且多在白天，看起來就像正常轉帳。
- **ULB**：FN 缺少 V14 的詐騙訊號（FN 的 V14 平均 SHAP 為 1.44，TP 為 7.71），與金額大小無關。

### 4.5 結論與限制

- **結論**
  - 三個資料集上，最好的都是**梯度提升樹（XGBoost）**，RF 與 MLP 次之。
  - 好壞的主因是**詐騙訊號為非線性交互作用**。另外兩件事比換演算法更重要：**特徵是否含行為歷史**，以及**門檻是否依成本選擇**。
  - 重抽樣不是必要的；stacking 只在 Sparkov 有小幅提升。
- **限制**
  - 兩個資料集是模擬資料。
  - C_a 是假設值。
  - ULB 的詐騙太少，test 的雜訊大。
  - 以下是看過 test 之後的觀察，沒有用來更改任何選擇：PaySim 的切分方式是看過整月的交易量後決定的；PaySim 的不平衡處理在 CV 上變差、在 test 上變好（加權回 train 比例後差距仍在，所以不是比例造成的）；金額感知規則。

---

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

---

## AI 使用聲明（AI usage disclosure statement）

> "Did you use any AI tools (such as ChatGPT, Claude, or similar) in completing this assignment? If so, please briefly describe how you used them (e.g., writing the codes, writing the report, etc.) and which specific AI tools you used. If not, simply answer 'No'."

〔草稿，請你確認或修改〕是。我使用 Anthropic 的 **Claude Code**（模型 Claude Opus 5.5），用途如下：
- 撰寫與審查資料下載、前處理、特徵工程、模型訓練與評估的 Python 程式；
- 執行實驗，並檢查結果是否一致、是否有資料洩漏；
- 產生圖表；
- 撰寫報告初稿。

題目、資料集與評估方法的決定，以及報告內容的檢查，由我本人負責。

---

## 附錄（不計入頁數）

![圖 5 PaySim 交易量](../results/report_figures/fig5_paysim_volume.png)

**圖 5**　PaySim 每小時的正常交易量（上）與詐騙數（下）。虛線為 train / test 的切分點。step 400 之後正常交易幾乎消失，但每小時的詐騙數維持不變。

![圖 6 Sparkov SHAP](../results/report_figures/fig6_sparkov_shap.png)

**圖 6**　Sparkov 最終 XGBoost 的 SHAP beeswarm。大金額、高的過去 24 小時消費、深夜，都把預測推向詐騙。

![圖 7 PaySim 學習曲線](../results/report_figures/fig7_paysim_learning_curves.png)

**圖 7**　PaySim 學習曲線，驗證期間固定為最後一個 fold。橘線（最近的資料）在 10% 以上的訓練量都高於藍線（隨機資料）。限制：只有一個驗證期間。

![圖 A1 Stacking](../results/report_figures/figA1_stacking.png)

**圖 A1**　Stacking 與 XGBoost 在三個資料集上的比較。

![圖 A2 打亂 CV](../results/report_figures/figA2_sparkov_cv_shuffle.png)

**圖 A2**　Sparkov：依時間 CV、打亂 CV、依卡片分組的打亂 CV，與 test 的比較。

![圖 A3 PaySim SHAP](../results/report_figures/figA3_paysim_shap.png)

**圖 A3**　PaySim 最終 XGBoost 的 SHAP。

**表 A1　每個 fold 的驗證詐騙數**

| | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|
| ULB | 73 | 52 | 31 | 84 | 33 |
| Sparkov | 1,054 | 1,031 | 1,091 | 1,363 | 1,225 |
| PaySim | 1,336 | 474 | 591 | 570 | 512 |
