# 11: 重現性檢查與 training/README.md

**Status:** ready-for-agent
**Blocked by:** 08, 10
**平行：** Wave D，可與 05 同時進行
**Spec：** Reproducibility（stories 70–74）、官方 Submission Format

## Objective
確保 `training/` 可以從零重建兩個 LoRA（重現失敗 = 0 分），並把 `training/README.md` 依 manifest 填成可通過官方 checker 的版本。

## Scope
**包含**
- 重現性檢查流程（可做成 notebook 或 `training/` 內的腳本，二擇一並在 README 說明）：從乾淨 clone 指定 commit → `bash download.sh` → smoke 訓練 → 比對 data hash、config hash 與前 N 步 val-loss 是否與參考 manifest 一致（容許 GPU 非決定性造成的小誤差，閾值寫在設定中）。
- `training/README.md`：依模板回答 9 個問題——環境（額外套件與版本、kernel）、硬體與時間、資料來源與 `download.sh`、config 位置與關鍵設定、依序執行的指令與輸出位置、thinking off、哪個 checkpoint 對應 seller／buyer、persona 產生方式、其他注意事項。數字從 08 的 metadata／manifest 取得；尚未有正式結果的欄位以明確的 TODO 標記，並在最終提交前由 Round 結論補上。
- 標題與作者行改為實際內容，使官方 checker 不再拒絕。

**不包含**：完整訓練本身；persona 內容；報告。

**檔案歸屬（獨占）**：`training/README.md`、重現性檢查腳本或 notebook。

## Acceptance Criteria
- [ ] 在新的 Colab runtime 從乾淨 clone 執行重現性檢查，smoke 結果與參考 manifest 一致（R012 的 manifest 為參考）。
- [ ] README 中列出的指令序列可逐字執行。
- [ ] 10 的 builder dry-run 加上本 README 後，官方 checker 不再因 README 拒絕；剩餘的未答問題警告只對應已標記 TODO 的欄位。
- [ ] README 中不含任何私人憑證或需要手動下載的步驟。

## 所需讀取的文件
- `training/README.md`（模板）、`docs/SUBMISSION.md`、`scripts/check_submission.py`
- `docs/2026-ADL-Final.md`（重現性相關規定）
- Ticket 06、08 的 entry point 與 metadata；Ticket 10 的 builder

## 測試及驗證方式
- Colab GPU（≈ 0.5 GPU-h，需使用者同意）：乾淨 clone 重現 smoke。
- 本機：builder dry-run + 官方 checker。
