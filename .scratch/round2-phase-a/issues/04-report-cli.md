# 04: `adlresearch.report` 統一回報（A3）

**Status:** ready-for-agent
**Blocked by:** 02, 03

## What to build
一個指令取代第一輪需要手動貼的多個 grep / metrics / analyzer 輸出：
`python -m adlresearch.report [--runs-dir runs] [--run RUN_ID ...] [--metrics DIR] [--format md|json] [--tracker-out PATH]`

每個 run 列出：狀態（票 03）、session 列表、GPU-h、每市場時間、失敗分布（有 `analysis/failure_distribution.json` 才列）、判定結果（有 metrics 目錄才列，票 02 的美元判定）、gate 結果（每市場 ≤ 40 分鐘、B0 no_call ≤ 20%、剩餘預算）。最後列出帳本總計與剩餘預算。
`--tracker-out` 產生由 artifacts 生成的 Tracker 事實視圖（Run ID、狀態、GPU-h、關鍵指標、artifact 路徑），寫到指定檔案；**不覆寫**手寫的 EXPERIMENT_PLAN 或既有 tracker。

## Acceptance Criteria
- [ ] 在 `tests/fixtures/mock_run_p1`（及合成 manifest）上，md 與 json 輸出與 golden file 一致。
- [ ] 缺少的 artifact（沒有 analysis、沒有 metrics）顯示為「無資料」而不是報錯。
- [ ] 輸出不含時間戳以外的不確定內容（同輸入同輸出）；時間由參數注入以利測試。
- [ ] json 輸出有固定 schema 版本。
- [ ] 一個 runs 目錄裡同時有 pending / running / completed / failed 的 run 時，全部正確列出。
