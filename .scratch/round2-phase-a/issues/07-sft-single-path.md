# 07: SFT 單一執行路徑（A6）

**Status:** resolved
**Blocked by:** 01

## What to build
`notebooks/02_sft.ipynb` 改為呼叫 `python -m adlresearch.sft_run`，不再自行重複預處理 / 訓練 / 檢查步驟與另一套 GPU-h 帳本。`sft_run` 新增 `--run-id`（預設維持 R012 / R030 / R031 的現行對應），讓 M3 的抽樣版本可以用新的 Run ID。

## Acceptance Criteria
- [x] notebook 只保留 Colab 專屬的部分（掛載 Drive、安裝、設定參數），其餘一行呼叫 `sft_run`；GPU-h 只由 `sft_run` 寫入 manifest。
- [x] `--run-id` 有測試：預設對應不變；自訂 ID 寫入 manifest；與已存在且 completed 的 run 衝突時拒絕。
- [x] 不改變 `training/` 的行為。
- [x] COLAB_RUNBOOK / LAB_3090_RUNBOOK 的 SFT 指令與 notebook 一致。

## Comments
- `adlresearch/sft_run.py`：新增 `--run-id`（`run_id_for(role, mode, run_id=None)`，`run(..., run_id=None)`）。預設對應不變（smoke -> R012、full seller/buyer -> R030/R031）。自訂 ID 需符合 `[A-Za-z0-9][A-Za-z0-9_-]*`（它會變成目錄名）；自訂 ID 若已被其他 run 目錄的 manifest 使用則拒絕；同目錄已 completed 沿用既有的「already completed」拒絕。刻意只在「明確指定」時做跨目錄衝突檢查，因為預設的 R012 本來就被 seller / buyer smoke 共用，不能改變既有行為。
- `notebooks/02_sft.ipynb` 重寫為 8 個 cell：參數（新增 `RUN_ID`、`DECLARED_GPU_H`）、掛載 Drive + `sh()`、clone / 安裝 / kernel / nvidia-smi（Colab 專屬）、**一行 `python -m adlresearch.sft_run ...`**、唯讀地印出 manifest 摘要與帳本。已移除 notebook 自己的 download / prefix check / preprocess / train / adapter check / vLLM check 與另一套 GPU-h manifest。JSON 結構驗證過（`json.load`、每個 code cell `compile`）；未能在 Colab 實際執行。工作目錄佈局（`DRIVE_DIR/prepared|sft|sft_ckpt|runs`）與舊 notebook 相同，Drive 上既有的輸出可以接續。
- 文件：`COLAB_RUNBOOK.md` 新增第 5 節（M1b，含 notebook 實際執行的指令）、`LAB_3090_RUNBOOK.md` 第 2 節註明 notebook 呼叫同一個指令並說明 `--run-id`；另修正第 3 節 sync 指令的換行（票 06 遺留的格式小錯）。
- 未改動 `training/`。
- 測試：`tests/test_sft_run.py` 新增 4 個（預設對應不變、自訂 ID 寫入 manifest 與帳本、衝突 / 非法 ID 拒絕、CLI 傳遞）。兩套測試共 **241 passed, 1 skipped**（skip 同票 01）。
