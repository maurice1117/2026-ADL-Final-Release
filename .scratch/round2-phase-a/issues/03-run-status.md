# 03: Run 狀態判定（A2）

**Status:** ready-for-agent
**Blocked by:** 01

## What to build
一個純函式：給定 Run ID、`experiments/` 與 runs 目錄、以及「現在時間」，回傳六種狀態之一，並附判定理由：
- **pending**：`experiments/` 有 config，沒有 manifest
- **running**：manifest 狀態為 running，且 heartbeat 未過期
- **interrupted**：狀態為 running／lost 但 heartbeat 已超過 3 倍間隔、或 exit code 130、或 status 為 interrupted
- **failed**：status 為 failed
- **completed**：status 為 completed（mock run 另外標示為 mock，不算 completed 的正式結果）
- **not found**：沒有 config 也沒有 manifest

同時適用於市場評估（materialize）與 SFT（sft_run）兩種 manifest。

## Acceptance Criteria
- [ ] 以合成 manifest 加固定時鐘測試六種狀態，以及 eval／SFT 兩種 manifest 形狀。
- [ ] 不讀取時鐘以外的外部狀態；不修改任何 manifest。
- [ ] 一個有多個 session（含 lost）的 run，回傳的 GPU-h 與 `BudgetLedger` 計算一致。
