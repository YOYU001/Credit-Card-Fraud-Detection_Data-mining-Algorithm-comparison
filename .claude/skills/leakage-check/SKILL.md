---
name: leakage-check
description: 自動檢查 Sparkov 的每張卡歷史特徵、PaySim 的收款帳戶歷史特徵，有沒有用到未來資料、當筆交易本身或詐騙標籤。只要修改了 src/preprocess.py 的特徵（新增、刪除、改視窗），或重新產生 data/processed/ 之後，都要執行。
---

# leakage-check：Sparkov / PaySim 特徵洩漏檢查

## 用途
確認 `src/preprocess.py` 裡的 `sparkov_features` 算出來的「卡片歷史特徵」只用到**同一張卡、時間嚴格更早**的交易（PaySim 的 `paysim_features` 同理：同一個收款帳戶、step 嚴格更早，見注意事項）：
- 不能用到未來的交易
- 不能用到當筆交易本身，同一秒的其他交易也不算「過去」
- 不能用到 `is_fraud` 標籤

## 什麼時候用
- 新增、刪除或修改任何 Sparkov 特徵之後
- 重新跑 `src/preprocess.py` 產生 `data/processed/` 之後
- 交報告前做最後確認

## 怎麼執行
在專案根目錄執行：
```
C:\Users\User\anaconda3\envs\data_mining_final_project\python.exe .claude/skills/leakage-check/scripts/check_sparkov_leakage.py
C:\Users\User\anaconda3\envs\data_mining_final_project\python.exe .claude/skills/leakage-check/scripts/check_paysim_leakage.py
```
選用參數：`--samples 300`（暴力驗算額外隨機抽幾筆）、`--seed 42`。大約需要 25 秒。

## 四項檢查
| 檢查 | 做法 | 能抓到什麼 |
|---|---|---|
| 1. label isolation | 把含有 `is_fraud` 的資料丟給特徵函式，函式必須拒絕 | 特徵用到標籤 |
| 2. brute force | 隨機抽 N 筆，加上所有同一秒的交易、每張卡的前 2 筆（沒有歷史的情況）、間隔達到 30 天上限的交易，只用「同卡、時間更早」的交易手算一次，跟程式的結果逐一比對 | 把當筆交易或同一秒的交易算進「過去」、視窗邊界算錯、沒有歷史時的補值錯誤 |
| 3. future perturbation | 在兩個時間點（時間中位數、官方 train/test 分界）各做一次：把之後的交易金額改掉、刪掉一半，重算特徵，之前的每一筆都必須完全不變 | 用到未來的交易；test 期間影響 train 期間的特徵 |
| 4. processed files | `data/processed/sparkov_*.parquet` 的特徵、`y`、`t`、`cc_num` 必須等於重新產生的結果 | 模型讀到的檔案跟檢查過的不是同一份 |

## 輸入與輸出
- 輸入：`data/sparkov/*.parquet`（原始資料）、`data/processed/sparkov_*.parquet`、`src/preprocess.py`
- 輸出：每項印出 `[PASS]` 或 `[FAIL]` 加上細節，最後印出 `ALL PASS` 或失敗清單
- Exit code：0 代表全部通過，1 代表有任何一項失敗

## 注意事項
- 新增歷史特徵時，要在腳本的 `HISTORY` 清單和 `expected_row()` 加上這個特徵的「手算版本」，否則第 2 項不會檢查到它。
- 這個檢查本身驗證過有效：故意把視窗改成 `closed="both"`，讓當筆交易被算進去，第 2 項和第 4 項就會 FAIL（2026-12-14 測試）。
- **PaySim**（`check_paysim_leakage.py`，約 2 分鐘）：同樣四項檢查，對象是 `paysim_features` 的 7 個收款帳戶歷史特徵。「過去」= 同一個收款帳戶、**step 嚴格更早**的交易（同一個 step 的交易互相不算過去），而且五種交易類型都算進歷史。label isolation 同時檢查 `isFraud` 和 `isFlaggedFraud`。future perturbation 的兩個時間點是 step 中位數和 train/test 切點（step 354）。這個檢查也驗證過有效：故意把視窗改成包含當下的 step，第 2 項和第 4 項就會 FAIL（2026-12-15 測試）。
- PaySim 的四個餘額欄位依資料說明不能當特徵，只以 `demo_*` 欄位存在 processed 檔裡，供「如果用了會虛高多少」的對照實驗使用，不在特徵清單 `PAYSIM_NUMERIC` 裡。
- ULB 沒有卡片歷史特徵，所以不在檢查範圍內；ULB 的洩漏風險在切分和建模 pipeline，那部分由 `qa` 檢查。
