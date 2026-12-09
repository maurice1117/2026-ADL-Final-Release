# 02: 判定規則改為美元差（A1）

**Status:** resolved
**Blocked by:** 01
**依據：** `refine-logs/EXPERIMENT_PLAN.md` §3.6 修訂（2026-12-09，使用者確認，B1–B3 任何結果之前）

## What to build
metrics 的成對比較改用**同一 block 內的 raw 美元差**作為主判定：seller 用 profit、buyer 用 surplus，單位為每市場美元。效果 ⇔ |Δ| ≥ $20/市場 **且** 95% block bootstrap CI（閉區間）不含 0。錨點分數差保留為參考欄位（官方尺度），不參與判定。

## Acceptance Criteria
- [x] 成對比較（B1−B0、B2−B0、B3−B2、交互作用）同時輸出美元差與錨點分數差兩組 delta / CI；`verdict` 只由美元差決定。
- [x] 錨點無法計算（錨點重合）時，美元判定仍可得出結果。
- [x] `required_economies` 以 $20 為偵測量重算；gate（> 3 個 economy → report_to_user）沿用。
- [x] 測試：Δ 恰為 $20、CI 剛好碰 0、負向效果、錨點為 None 等邊界案例；固定 seed 可重現。
- [x] 模組 docstring 與 markdown 摘要寫明主判定為美元差、錨點分數為參考，並註明修訂日期。
- [x] 輸出 schema 版本號遞增；既有欄位不刪除（只新增）。

## Comments
- `adlresearch/metrics.py`：成對比較的 `verdict/direction/reason` 改由 raw 美元 block 差決定（|Δ| ≥ $20 且 95% bootstrap CI 閉區間不含 0）。`_estimate()` 對錨點分數與 raw_score 各算一次 delta / CI / SD；錨點欄位（`delta, ci_low, ci_high, sd_block, sd_economy`）保留為參考，新增 `blocks_usd, delta_usd, ci_low_usd, ci_high_usd, sd_block_usd, sd_economy_usd, threshold_usd`。錨點重合（anchor_score None）時美元判定仍可得出。
- `required_economies` 以 $20 重算（`sd_economy_usd`），gate（> 3 → `report_to_user`）沿用。
- `SCHEMA_VERSION` 1 → 2；PAIRED_COLUMNS 只新增、既有欄位順序不變；SCHEMA.md、模組 docstring、markdown 摘要註明主判定為美元差、錨點分數為參考，修訂日期 2026-12-09。美元 bootstrap 用獨立 seed key（`...:usd`），固定 seed 可重現。
- 測試（`tests/test_metrics.py`）：Δ 恰為 $20、19.99、CI 剛碰 0（正/負向）、負向效果、錨點為 None、「錨點差 ≫ 0.10 但美元差 < $20 → 無法區分」、schema 只加欄位、seed 重現。
- 結果：兩套測試 **187 passed, 1 skipped**（skip 同票 01：缺 torch）。
- 偏離／注意：`results.json` 的 `settings.effect_threshold` 鍵被取代為 `effect_threshold_usd` + `anchor_reference_threshold`（settings 不是欄位 schema，但嚴格來說是移除了一個鍵）。`delta/ci_*` 仍是錨點尺度，讀 CSV 時請用 `delta_usd/ci_*_usd` 搭配 `verdict`。`required_economies` 語意由「偵測 0.10 分」變為「偵測 $20」。
