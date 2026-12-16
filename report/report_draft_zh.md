# 信用卡詐騙偵測：比較 11 種演算法在三個資料集上的表現

ECE 50836 Introduction to Data Mining（Fall 2026）期末專題　｜　作者：〔姓名 / 學號〕

## 1. 實驗目的

銀行要在每筆交易發生時決定要不要擋下來：漏掉一筆詐騙就賠掉整筆金額，誤報太多又浪費審核人力。我們把它當成**極度不平衡的分類問題**（詐騙不到 1%）。輸入是一筆交易的金額、時間，以及帳戶「在這筆之前」的紀錄；輸出是 0～1 的詐騙分數，超過分數線就發出警示。另外也試了**異常偵測**（只看正常交易，把不像正常的當成可疑）。我們想回答兩個問題：(1) 11 種演算法哪個最好？為什麼？跟資料特性有什麼關係？(2) 面對「詐騙太少、資料隨時間改變、可用資訊有限」三個難處，哪些方法真的有用？

## 2. 實驗方法與材料

**資料集。** 使用三個特性刻意不同的公開資料集（表 1）。

**表 1　三個資料集**

| | ULB | Sparkov | PaySim |
|---|---|---|---|
| 連結 | [Kaggle: mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | [Kaggle: kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) | [Kaggle: ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1) |
| 來源 / 期間 | 歐洲真實刷卡紀錄，2 天 | 模擬的美國刷卡紀錄，2019–2020 | 模擬的行動支付轉帳，30 天 |
| 筆數 / 詐騙比例 | 284,807 / 0.17% | 1,852,394 / 0.52% | 2,770,409 / 0.30%（只用有詐騙的 TRANSFER、CASH_OUT） |
| 詐騙比例 train → test | 0.18% → 0.13% | 0.58% → 0.39% | 0.18% → 0.77% |
| 特色 | 欄位被 PCA 匿名化，看不懂；test 只有 97 筆詐騙 | 欄位看得懂，可以算出每張卡的消費習慣 | 餘額欄位會洩漏答案；後半個月正常交易突然變很少 |

**特徵。** 三個資料集都用金額（取 log）和小時（含 sin / cos）。我們另外自己做了「過去紀錄」特徵：Sparkov 有 8 個「這張卡過去的紀錄」（例如過去 24 小時刷了幾次、刷了多少錢、這筆是平均的幾倍），PaySim 有 7 個「收款帳戶過去的紀錄」。這些特徵**只用這筆之前的交易**來算，並用自動檢查程式確認沒有偷看未來。PaySim 的四個餘額欄位會直接透露答案：97.8% 的詐騙把帳戶餘額全部轉光，正常交易幾乎沒有（0.0%），所以我們不用它們。細節見附錄 A。

**演算法。** 監督式 9 種：Logistic Regression（LR）、Naive Bayes、KNN、Decision Tree、SVM、Random Forest（RF）、AdaBoost、XGBoost、MLP。非監督式 2 種：Isolation Forest、Autoencoder（只用正常交易訓練）。最後再試 stacking（把幾個模型的分數合起來）。每個演算法各試 2～3 組參數（附錄表 A1）。

**評估方式（三個資料集都一樣，附錄圖 A1）**
- **依時間切分**：較早的資料拿來訓練、較晚的拿來測試（切分點見附錄 A.1），就像真實情況只能用過去預測未來。Test 只在所有決定都做完後評分一次。
- **挑參數**：在 train 裡做依時間的 5 折交叉驗證（TimeSeriesSplit），選平均 PR-AUC 最高的參數。
- **主要指標 PR-AUC**：看模型能不能把詐騙排在前面，亂猜的分數約等於詐騙比例。Accuracy 不適用，因為在 ULB 全部猜「正常」就有 99.8%。
- **分數線**：只用交叉驗證的預測來選，規則是**總損失最小**。漏掉一筆詐騙損失其金額，每次警示花審核成本 C_a（刷卡資料 C_a = 5；PaySim 金額約大 3,600 倍，所以 C_a = 18,000）。節省率 = 1 − 總損失 / 詐騙總金額。
- **詐騙太少**：class weight、undersampling、SMOTE、ADASYN 只用在訓練資料上，驗證和測試資料維持原本比例。

## 3. 實驗結果

**表 2　PR-AUC：交叉驗證平均 ± 標準差 → test（粗體 = 交叉驗證最高）**

| 演算法 | ULB | Sparkov | PaySim |
|---|---|---|---|
| **XGBoost** | **.796 ± .043** → .778 | **.970 ± .012** → .968 | **.388 ± .030** → .414 |
| MLP | .767 ± .051 → .798 | .965 ± .014 → .964 | .365 ± .111 → .442 |
| Random Forest | .775 ± .047 → .794 | .951 ± .019 → .950 | .309 ± .153 → .297 |
| AdaBoost | .784 ± .052 → .765 | .938 ± .016 → .927 | .265 ± .096 → .458 |
| Decision Tree | .696 ± .067 → .626 | .864 ± .042 → .867 | .251 ± .130 → .258 |
| SVM（5 萬筆） | .647 ± .086 → .757* | .853 ± .033 → .825 | .264 ± .084 → .347 |
| KNN | .707 ± .027 → .777 | .789 ± .031 → .760 | .166 ± .084 → .301 |
| LR | .701 ± .093 → .725 | .593 ± .042 → .529 | .140 ± .051 → .324 |
| Naive Bayes | .062 ± .032 → .050 | .309 ± .049 → .254 | .028 ± .015 → .127 |
| Isolation Forest | .172 ± .178 → .068 | .297 ± .073 → .230 | .076 ± .021 → .256 |
| Autoencoder | .175 ± .193 → .090 | .263 ± .052 → .208 | .028 ± .017 → .017 |
| 亂猜（test 詐騙比例） | .0013 | .0039 | .0077 |

\* 10 組不同訓練子樣本的平均（± .008）。

- **XGBoost 在三個資料集的交叉驗證都是第一**，所以三個最終模型都是 XGBoost。RF、AdaBoost、MLP 緊追在後；LR、Naive Bayes 和兩個非監督方法在後段。
- **難度差很多**：Sparkov 約 .97，ULB 約 .80，PaySim 只有約 .39。ULB 前 6 名的 test 只差約 .04，和誤差差不多，看不出明確贏家。PaySim 的 test 詐騙比例是 train 的 4 倍，所以交叉驗證和 test 分數不能直接比。
- **ROC-AUC 會騙人**：ULB 上的 Naive Bayes ROC-AUC 有 .962，PR-AUC 卻只有 .050。

**表 3　最終模型（XGBoost，用「損失最小」規則選分數線）的 test 結果**

| 資料集 | 警示數 | 抓到 / 誤報 / 漏掉 | Precision | Recall | 節省率（若用 F1 規則） |
|---|---|---|---|---|---|
| ULB | 77 | 68 / 9 / 29 | .883 | .701 | .712（.712） |
| Sparkov | 3,749 | 2,098 / 1,651 / 47 | .560 | .978 | **.975**（.948） |
| PaySim | 8,262 | 2,605 / 5,657 / 1,653 | .315 | .612 | **.852**（.685） |

![圖 1](../results/report_figures/fig4_threshold_features.png){width=6.2}

**圖 1**　(a) 不同分數線規則在 test 上的節省率；「test oracle」是直接在 test 上找最好的分數線，只當上限參考。(b) 拿掉「過去紀錄」特徵，或加回 PaySim 餘額欄位後，交叉驗證 PR-AUC 的變化。

**表 4　面對資料難處的做法與結果**

| 難處 | 做法 | 結果 |
|---|---|---|
| 漏報和誤報的代價不同 | 用「損失最小」選分數線 | Sparkov 總損失減半（59,268 → 28,447），PaySim 節省率 .685 → .852。但警示變多，F1 反而下降：F1 高 ≠ 省最多錢 |
| 可用資訊太少 | 自己做「過去紀錄」特徵 | 拿掉後 5 折全部變差：強模型 Sparkov −.06～−.07，PaySim −.08～−.09 |
| 欄位洩漏答案 | PaySim 不用餘額欄位 | 加回去後 PR-AUC 跳到將近 1.0（XGBoost .997），等於直接看答案 |
| 詐騙太少 | 四種重抽樣 / 加權方法 | 依交叉驗證大多沒幫助，PaySim 全部變差（test 反而變好，附錄 B.2）；只有 Sparkov 的樹模型小幅 +.005～+.012 |
| 資料隨時間改變 | 依時間 vs 打亂順序評估；比較用最近的資料訓練（未採用） | 打亂順序會讓 Sparkov 多估約 1.5 個百分點；PaySim 只用最近 25～50% 的資料反而更好（最後一折驗證 .483 vs .428） |
| 單一模型不夠 | Stacking | 只有 Sparkov 小幅變好（+.008，誤報少 28%），所以最終模型還是 XGBoost |

## 4. 討論

**為什麼樹模型（尤其 XGBoost）最好？** 詐騙通常是「幾個條件同時成立」：金額大、在深夜、在網購類別、過去 24 小時突然刷很多（SHAP 分析，附錄圖 B3）。樹模型一層一層問「金額大嗎？是深夜嗎？」，天生適合抓這種組合，也不怕金額有極端大的值。XGBoost 還會一輪一輪專門修正猜錯的交易，在 PaySim 也是各折之間最穩定的。MLP 在 ULB 這種 PCA 連續數值上也很好（test .798）。

**為什麼其他演算法比較差？**
- **LR 只能畫一條直線。** ULB 的 V14 等欄位單一方向就分得開（.725），但 Sparkov 的組合條件分不開（.529）。讓 LR 學曲線和交互作用後，第 5 折從 .618 升到 .945，證明問題是模型太簡單。
- **Naive Bayes** 假設特徵彼此獨立、而且是常態分布，在這裡都不成立。**KNN、SVM** 靠距離判斷，又跑不動大資料（SVM 只能用 5 萬筆）。
- **非監督方法**找的是「少見的交易」，但詐騙並不特別少見：正常的大額消費也很多。所以它們在三個資料集都失敗。有標籤可以學時，應該用監督式學習。

**為什麼三個資料集難度不同？** Sparkov 是規律性高的模擬資料，又能做消費習慣特徵；ULB 欄位看不懂，又只有 2 天和少量詐騙；PaySim 不用餘額後只剩金額、時間和收款帳戶紀錄，而且 99% 的交易，收款帳戶以前沒收過詐騙的錢。

**資料會隨時間改變。** PaySim 後半個月正常交易突然變少；交叉驗證第 4 折出現一批金額特別大的正常轉帳，讓 RF 掉到 .037（XGBoost 仍有 .348）。最好的分數線也會隨時間移動。**建議**：定期用最近的資料重新調整分數線，並考慮只用最近一段時間的資料訓練。

**限制。** 兩個資料集是模擬資料；審核成本 C_a 是假設值；Sparkov 漏掉的詐騙有 34% 是該卡的第一筆詐騙，這時還沒有異常紀錄可看。

**結論。** 依交叉驗證，三個資料集都是 XGBoost 最好（test 上前幾名差距多在誤差內），原因是詐騙是多個條件的組合。比換演算法更重要的是兩件事：**做好「過去紀錄」特徵**，以及**依實際損失選分數線**。重抽樣通常沒必要，stacking 只有小幅幫助。

<!-- pagebreak -->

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

## AI 使用聲明（AI usage disclosure statement）

> "Did you use any AI tools (such as ChatGPT, Claude, or similar) in completing this assignment? If so, please briefly describe how you used them (e.g., writing the codes, writing the report, etc.) and which specific AI tools you used. If not, simply answer 'No'."

〔草稿，請你確認或修改〕有。我使用 Anthropic 的 **Claude Code**（模型 Claude Opus 5.5），用途如下：
- 撰寫和檢查程式：資料下載、前處理、特徵、模型訓練和評估；
- 執行實驗，檢查結果是否一致、有沒有偷看未來的資料；
- 畫圖；
- 寫報告初稿。

題目、資料集和評估方式的決定，以及報告內容的最後檢查，由我自己負責。

## 附錄 A　方法細節

**A.1 評估流程**

![圖 A1](../results/report_figures/fig1_protocol.png)

**圖 A1**　三個資料集共用的評估流程：先依時間切成 train 和 test；在 train 裡做 5 折依時間的交叉驗證，每一折都是「用前面訓練、用緊接著的下一段驗證」。

- **切分點**
  - ULB：前 80% 的時間當 train。
  - Sparkov：用官方分好的檔案（以 2020-06-21 為界）。
  - PaySim：在累積到 80% 筆數的第 354 小時切開。不用 80% 的時間來切，是因為第 400 小時後正常交易幾乎消失（圖 B4），那樣切 test 只剩 5 萬筆，詐騙比例會變成 3.2%。這個切法是看過整個月的交易量後才決定的（只用筆數，沒有用標籤）。
- **每折的驗證詐騙數**：ULB 73 / 52 / 31 / 84 / 33；Sparkov 1,054 / 1,031 / 1,091 / 1,363 / 1,225；PaySim 1,336 / 474 / 591 / 570 / 512。每折至少 31 筆。
- **流程**：用 5 折平均 PR-AUC 挑參數 → 用整個 train 重新訓練 → test 評分一次。
- **其他指標**：除了 PR-AUC，也算 ROC-AUC、Precision、Recall、F1、MCC、混淆矩陣和損失。
- **C_a**：C_a = 5 是事先假設的，另外測了 1～50 的敏感度。PaySim 的 18,000 在看到任何 PaySim 門檻結果之前就定好了。

**A.2 前處理與特徵**
- **ULB（32 個特徵）**
  - V1–V28、log 金額、相對小時（含 sin / cos）。
  - 先刪掉 1,081 筆完全重複的資料，避免同一筆同時出現在訓練和驗證資料裡。
- **Sparkov（17 個數值特徵 + 1 個類別特徵）**
  - 交易本身：log 金額、小時、星期幾、消費類別（14 類）。
  - 持卡人：年齡、性別、城市人口、住家到商家的距離。
  - 8 個卡片過去紀錄：過去 1 小時、24 小時、7 天的交易次數；過去 24 小時總金額；過去平均金額；本筆 / 平均；距上一筆的時間；是否為第一筆。
  - 時間欄位用 `trans_date_trans_time`。`unix_time` 被平移了約 7 年，而且同一張卡內會時間倒退，所以不用。
- **PaySim（12 個特徵）**
  - log 金額、是否 TRANSFER、小時（含 sin / cos）。
  - 7 個收款帳戶過去紀錄：是否為新帳戶、過去收款次數、過去 24 小時收款次數與金額、過去平均金額、本筆 / 平均、距上次收款多久。
  - 原始資料共 6,362,620 筆，其他三種交易類型沒有任何詐騙，所以不用。
  - `isFlaggedFraud` 是模擬程式自己的規則，也不用。
- **防止偷看未來**
  - 同一秒（同一小時）的交易不算「過去」；從不把答案當特徵。
  - 檢查程式做兩件事：(a) 抽樣後只用更早的資料重算，結果必須完全一致；(b) 竄改未來資料後，過去特徵必須不變。全部通過。
  - 故意放進的錯誤也能被抓到。
- 標準化與重抽樣都放在 Pipeline 裡，只在訓練資料上做。

**表 A1　演算法設定（選定值依序為 ULB / Sparkov / PaySim）**

| 演算法 | 固定設定 | 試的參數 | 選定值 |
|---|---|---|---|
| LR | 標準化 | C ∈ {0.01, 1} | 0.01 / 1 / 1 |
| Naive Bayes | Gaussian | var_smoothing ∈ {1e-9, 1e-3} | 1e-3 / 1e-9 / 1e-9 |
| KNN | 標準化、距離加權；最多 20 萬筆訓練 | k ∈ {5, 25} | 25 / 25 / 5 |
| Decision Tree | 葉子至少 20 筆 | 深度 ∈ {6, 12, 20} | 6 / 20 / 12 |
| SVM（RBF） | 標準化；最多 5 萬筆訓練 | C ∈ {0.1, 1} | 1 / 1 / 1 |
| Random Forest | 200 棵樹 | 葉子最少筆數 ∈ {1, 10} | 1 / 1 / 10 |
| AdaBoost | 200 回合；最多 30 萬筆訓練 | 小樹深度 ∈ {1, 3} | 3 / 3 / 3 |
| XGBoost | 300 棵樹，learning rate 0.1 | 深度 ∈ {4, 8} | 8 / 8 / 4 |
| MLP | 標準化，(64, 32)，最多 30 輪 | alpha ∈ {1e-4, 1e-2} | 1e-2 / 1e-2 / 1e-4 |
| Isolation Forest | 200 棵樹 | 取樣數 ∈ {256, 4096} | 4096 / 256 / 4096 |
| Autoencoder | 只用正常交易訓練；最多 30 萬筆 | 中間層 ∈ {4, 8} | 8 / 8 / 8 |
| Stacking | XGBoost + MLP + Autoencoder 的分數 → LR | C ∈ {0.01, 0.1, 1, 10} | — |

有筆數上限的模型是隨機抽樣訓練，詐騙比例不變；驗證和測試資料一律全部評分。全部用 scikit-learn、imbalanced-learn、XGBoost，亂數種子 42。

## 附錄 B　補充結果

![圖 B1](../results/report_figures/fig2_algorithms.png)

**圖 B1**　11 種演算法在三個資料集上的 PR-AUC（表 2 的圖形版）。黑點是交叉驗證，綠色菱形是 test。

![圖 B2](../results/report_figures/fig3_imbalance.png)

**圖 B2**　四種處理「詐騙太少」的方法，和不處理相比，交叉驗證 PR-AUC 的變化（藍 = 變好，橘 = 變差）。LR 在 ULB 上變好、在 Sparkov 上大幅變差；MLP 用 SMOTE / ADASYN 在 ULB 上變差。

![圖 B3](../results/report_figures/fig6_sparkov_shap.png){width=5}

**圖 B3**　Sparkov 最終 XGBoost 的 SHAP 圖。每個點是一筆交易，越往右越像詐騙。金額大、過去 24 小時刷很多、深夜，都讓分數變高。

![圖 B4](../results/report_figures/fig5_paysim_volume.png)

**圖 B4**　PaySim 每小時的正常交易量（上）和詐騙數（下），虛線是 train / test 分界。

![圖 B5](../results/report_figures/fig7_paysim_learning_curves.png)

**圖 B5**　PaySim 學習曲線。橘線（用最近的資料訓練）在 10% 以上的訓練量都高於藍線（隨機抽樣）。限制：只有一段驗證期間。

![圖 B6](../results/report_figures/figA1_stacking.png)

**圖 B6**　Stacking 和 XGBoost 的比較。

**B.1 案例分析（抓到 / 誤報 / 漏掉）**
- **Sparkov**
  - 抓到的詐騙：金額大（中位數 404，約是該卡平均的 5.5 倍），85% 在晚上 10 點到早上 4 點。
  - 誤報：大多是深夜、前 24 小時刷比較多的小額正常消費；每筆只花 5 元審核成本，所以「損失最小」規則刻意接受。
  - 漏掉的 47 筆：多在白天、低風險類別，34% 是該卡的第一筆詐騙（抓到的只有 9%）。
- **PaySim**：抓到的是夜間大額交易（中位數 94.5 萬）；漏掉的金額（中位數 24.3 萬）接近一般正常轉帳，而且多在白天。
- **ULB**：漏掉的詐騙缺少 V14 訊號（V14 平均 SHAP：漏掉 1.44、抓到 7.71），跟金額無關。

**B.2 其他補充**
- **LR 的驗證**：在 Sparkov 第 5 折，原始 LR .618 → 加 spline .846 → 再加「類別 × 數值」.945（XGBoost .980）。學習曲線上 LR 的訓練和驗證分數差不多，是模型太簡單。
- **打亂順序的交叉驗證**（Sparkov）：比 test 多估 1.2～1.6 個百分點，標準差少估約 5 倍；依時間的交叉驗證平均和 test 只差 .001。
- **PaySim 第 4 折**：第 304–305 小時有一批金額特別大的正常轉帳（中位數 428 萬，整個 train 期間 48 萬），搶走了大部分模型的高分名額。
- **Stacking**：Sparkov test +.008（以卡片為單位的 bootstrap 95% 信賴區間 [.005, .010]），同樣用「損失最小」規則時誤報少 28%；ULB、PaySim 沒有穩定的提升。Autoencoder 的權重在 Sparkov、PaySim 接近 0（ULB 為 +0.44，但不穩定）。
- **SVM（ULB）**：只跑一次是 .781；換 10 組 5 萬筆子樣本平均為 .757 ± .008。
- **看過 test 之後才發現、沒有因此改變任何決定的事**
  - 「分數 × 金額」規則對最終 XGBoost 在三個資料集的 test 上都更省錢（圖 1a 黃色），列為未來方向。
  - PaySim 的重抽樣在交叉驗證變差、在 test 變好。把 test 調回 train 的詐騙比例後差距仍在，所以不是比例不同造成的；原因待查。
  - 圖 1a 各分數線規則的比較是在 test 上做的，只能當事後確認；「損失最小」是事先依省錢目標決定的。
