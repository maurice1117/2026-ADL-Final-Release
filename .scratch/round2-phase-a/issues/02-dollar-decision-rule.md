# 02: 判定規則改為美元差（A1）

**Status:** ready-for-agent
**Blocked by:** 01
**依據：** `refine-logs/EXPERIMENT_PLAN.md` §3.6 修訂（2026-12-09，使用者確認，B1–B3 任何結果之前）

## What to build
metrics 的成對比較改用**同一 block 內的 raw 美元差**作為主判定：seller 用 profit、buyer 用 surplus，單位為每市場美元。效果 ⇔ |Δ| ≥ $20/市場 **且** 95% block bootstrap CI（閉區間）不含 0。錨點分數差保留為參考欄位（官方尺度），不參與判定。

## Acceptance Criteria
- [ ] 成對比較（B1−B0、B2−B0、B3−B2、交互作用）同時輸出美元差與錨點分數差兩組 delta / CI；`verdict` 只由美元差決定。
- [ ] 錨點無法計算（錨點重合）時，美元判定仍可得出結果。
- [ ] `required_economies` 以 $20 為偵測量重算；gate（> 3 個 economy → report_to_user）沿用。
- [ ] 測試：Δ 恰為 $20、CI 剛好碰 0、負向效果、錨點為 None 等邊界案例；固定 seed 可重現。
- [ ] 模組 docstring 與 markdown 摘要寫明主判定為美元差、錨點分數為參考，並註明修訂日期。
- [ ] 輸出 schema 版本號遞增；既有欄位不刪除（只新增）。
