# 04: `adlresearch.report` 統一回報（A3）

**Status:** resolved
**Blocked by:** 02, 03

## What to build
一個指令取代第一輪需要手動貼的多個 grep / metrics / analyzer 輸出：
`python -m adlresearch.report [--runs-dir runs] [--run RUN_ID ...] [--metrics DIR] [--format md|json] [--tracker-out PATH]`

每個 run 列出：狀態（票 03）、session 列表、GPU-h、每市場時間、失敗分布（有 `analysis/failure_distribution.json` 才列）、判定結果（有 metrics 目錄才列，票 02 的美元判定）、gate 結果（每市場 ≤ 40 分鐘、B0 no_call ≤ 20%、剩餘預算）。最後列出帳本總計與剩餘預算。
`--tracker-out` 產生由 artifacts 生成的 Tracker 事實視圖（Run ID、狀態、GPU-h、關鍵指標、artifact 路徑），寫到指定檔案；**不覆寫**手寫的 EXPERIMENT_PLAN 或既有 tracker。

## Acceptance Criteria
- [x] 在 `tests/fixtures/mock_run_p1`（及合成 manifest）上，md 與 json 輸出與 golden file 一致。
- [x] 缺少的 artifact（沒有 analysis、沒有 metrics）顯示為「無資料」而不是報錯。
- [x] 輸出不含時間戳以外的不確定內容（同輸入同輸出）；時間由參數注入以利測試。
- [x] json 輸出有固定 schema 版本。
- [x] 一個 runs 目錄裡同時有 pending / running / completed / failed 的 run 時，全部正確列出。

## Comments
- 新增 `adlresearch/report.py`（`python -m adlresearch.report [--runs-dir] [--experiments-dir] [--run ID ...] [--metrics DIR] [--format md|json] [--tracker-out PATH] [--limit-gpu-h] [--now ISO]`）。每個 run：狀態（票 03 `run_status`）、sessions、GPU-h、每市場分鐘（engine `metadata.json` 的 duration_s／市場數；沒有時退回 manifest wall_time，並標明來源）、失敗分布（`analysis/failure_distribution.json`）、判定（`--metrics` 的 `paired_comparisons.json`，依 run 的 role 篩選，主欄位為票 02 的美元差，錨點 Δ 為參考）、gate（每市場 ≤ 40 分鐘、B0 no_call ≤ 20%（取 `analysis/agent_markets.json`）、帳本剩餘預算）。缺資料一律顯示「無資料」（json 為 null / gate status `no_data`），不報錯。
- 決定性：輸出不含 runs 目錄絕對路徑；唯一不確定欄位 `generated_at` 由 `--now` 注入。JSON 有 `schema_version: adlresearch.report/1`。
- `--tracker-out`：寫 artifact 事實視圖（Run ID、狀態、GPU-h、關鍵指標、artifact 路徑），檔首有標記行；目標檔已存在且不是本工具產生的 → 拒絕覆寫（EXPERIMENT_PLAN.md 與手寫 tracker 安全）。
- 為取得 manifest 目錄，`BudgetLedger` 新增 `manifest_paths()`（`manifests()` 改為薄包裝，行為不變）；`RunStatus.manifest_dir` 現在有填值。
- 測試 `tests/test_report.py` 8 個：mock fixture 與 synthetic 混合 runs 目錄（pending/running/completed(含 lost session)/failed/SFT）的 md 與 json golden（`tests/fixtures/golden_report/`，`UPDATE_GOLDEN=1` 重生）、同輸入同輸出、缺 artifact、analyzer→metrics→report 串接、gate fail、tracker 不覆寫、`--run` 篩選。兩套測試共 **206 passed, 1 skipped**（skip 同票 01）。
- 備註：mock 的 B0 no_call gate 在沒跑 analyzer 時為「無資料」；在票 08 會用串接的結果驗證。
