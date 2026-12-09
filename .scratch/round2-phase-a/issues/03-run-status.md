# 03: Run 狀態判定（A2）

**Status:** resolved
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
- [x] 以合成 manifest 加固定時鐘測試六種狀態，以及 eval／SFT 兩種 manifest 形狀。
- [x] 不讀取時鐘以外的外部狀態；不修改任何 manifest。
- [x] 一個有多個 session（含 lost）的 run，回傳的 GPU-h 與 `BudgetLedger` 計算一致。

## Comments
- 新增 `adlresearch/run_status.py`：`run_status(run_id, experiments_dir=, runs_dir=, now=, heartbeat_s=60)` -> frozen `RunStatus`（state、reason、mock、kind、gpu_h、wall_time_s、sessions、last_heartbeat；`real_result` 屬性）。純函式，只讀檔，不寫 manifest，時鐘由 `now` 注入。
- 狀態規則照票：pending / running / interrupted / failed / completed / not_found；mock manifest（status `mock`）為 state=completed 且 `mock=True`、`real_result=False`。Heartbeat 取頂層 `written_at`（兩種 manifest 都每 60 秒重寫），沒有時退回最後一個 session 的 `ended_at`；兼容 `+00:00` 與 materialize 用的 `+0800` 格式。stale 門檻 = 3 x 60 s（恰好 180 s 仍算 running）。
- GPU-h 以 `BudgetLedger(runs_dir).manifests()` 過濾 run_id 後加總，與帳本一致（測試含 lost / interrupted / completed 三個 session）。
- 判斷取捨（票未明說）：頂層 status 為 `lost` 一律視為 interrupted（寫入者已死，heartbeat 不可信）；未知 status 歸為 failed 並在 reason 說明；`status failed` 且最後 session exit 130 -> interrupted。
- 測試：`tests/test_run_status.py` 11 個（六種狀態、邊界、eval/SFT 形狀、時間格式、不修改 manifest、mock fixture）。兩套測試共 **198 passed, 1 skipped**（skip 同票 01）。
