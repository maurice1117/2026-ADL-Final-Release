# 07: SFT 單一執行路徑（A6）

**Status:** ready-for-agent
**Blocked by:** 01

## What to build
`notebooks/02_sft.ipynb` 改為呼叫 `python -m adlresearch.sft_run`，不再自行重複預處理 / 訓練 / 檢查步驟與另一套 GPU-h 帳本。`sft_run` 新增 `--run-id`（預設維持 R012 / R030 / R031 的現行對應），讓 M3 的抽樣版本可以用新的 Run ID。

## Acceptance Criteria
- [ ] notebook 只保留 Colab 專屬的部分（掛載 Drive、安裝、設定參數），其餘一行呼叫 `sft_run`；GPU-h 只由 `sft_run` 寫入 manifest。
- [ ] `--run-id` 有測試：預設對應不變；自訂 ID 寫入 manifest；與已存在且 completed 的 run 衝突時拒絕。
- [ ] 不改變 `training/` 的行為。
- [ ] COLAB_RUNBOOK / LAB_3090_RUNBOOK 的 SFT 指令與 notebook 一致。
