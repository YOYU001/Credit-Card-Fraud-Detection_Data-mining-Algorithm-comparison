---
name: step-wrapup
description: 完成專案中一個步驟（例如下載資料、EDA、某個模型實驗、報告某一段）之後的收尾流程：更新 Progress.md → code-review → 修正 → 安全 commit 並 push → qa 驗證。每完成一個有意義的步驟就使用。
---

# step-wrapup：步驟收尾

## 用途
把「一個步驟做完」之後固定要做的事串成一套流程，確保每一步都有紀錄、有檢查、有版本，而且絕不會把 `.env`、資料集等不該上傳的東西推到 GitHub（repo 是公開的）。

## 什麼時候用
- 完成一個 pipeline 步驟（下載資料、EDA、前處理、特徵工程、某個模型或實驗）
- 完成報告的某一段
- 使用者說「commit」「push」「這步完成了」

## 怎麼執行（依序）
1. **更新 `Progress.md`**：狀態表打勾、決策紀錄加上日期、`Key facts` 補上報告會引用的數字、更新 `Next step`。
2. **code-review**：用 `code-review` subagent 檢查這一步新增或修改的程式。
3. **修正**：處理 Critical / Important 的問題；不修的項目要說明原因。修完重跑受影響的程式，確認輸出更新。
4. **安全 commit + push**（在專案根目錄執行）：
   ```
   C:\Users\User\anaconda3\envs\data_mining_final_project\python.exe .claude/skills/step-wrapup/scripts/safe_commit_push.py -m "標題（英文，祈使句）" -m "內文：做了什麼、重要發現"
   ```
   - 不想 commit 的檔案加 `--exclude 路徑`（例如 `--exclude .vscode/settings.json`）
   - 只想先檢查：加 `--dry-run`；只 commit 不 push：加 `--no-push`
5. **qa**：用 `qa` subagent 驗證這一步的結果（可重現、數字一致、沒有 leakage）。如果 qa 發現問題，修正後回到第 4 步再 commit 一次。
6. **回報使用者**：這一步的重點結果、code-review / qa 發現了什麼、commit 編號。

## 輸入與輸出
- 輸入：`-m` commit 訊息（可多個，第一個是標題）；選用 `--exclude`、`--dry-run`、`--no-push`、`--max-mb`
- 輸出：印出暫存的檔案清單、commit 編號、push 結果；失敗時印出原因並結束

## 注意事項
- 腳本遇到以下情況會**拒絕 commit 並取消暫存**：暫存了 `.env`、`data/`、`background_info/`、`.claude/settings.local.json`，或單檔超過 20 MB。
- commit 訊息沒有 `Co-Authored-By` 時會自動加上。
- 腳本會 `git add -A`：先確認工作目錄沒有不相關的半成品。
- `qa` 和 `code-review` 都是唯讀的，只回報問題，修改由主對話負責。
