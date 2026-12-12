# 06: R085 市場驗證 E4（GPU，⛔ 待授權）

**Status:** needs-info
**Blocked by:** 05（G-E = GO）
**依據：** 計畫 §3.2、§7.5

## What to build
- 以 `adlresearch.itemgen` 產生 E4（seed 104），登記 hash（`holdout: false`）；只用於本 run。
- 2 個市場，對稱席位交換（先確認規格允許固定座位）。
- 追蹤 no_stock rate、連續 no_stock、successful purchase rate 等（計畫 §7.5）；no_call ≤ 20% 底線。
