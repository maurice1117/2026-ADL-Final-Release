# 02: metrics 與 report 加入機制指標的成對比較

**Status:** ready-for-agent
**Blocked by:** 01
**依據：** Round 2 修訂 §4.2、§6

## What to build
metrics 在既有的主判定（surplus 美元差，$20）之外，另外對機制指標做 B1−B0 的同 block 成對比較，重用既有的 block bootstrap 與 seed：
- **M_dup**（既有 `wasted_cash`）：成功 ⇔ 差 ≤ −$20 且 95% CI 不含 0
- **M_miss**：成功 ⇔ 差 ≤ −0.15 且 CI 不含 0
- **M_negbuy**、**no_call 率**：只報告差與 CI（副作用檢查，無門檻）
機制指標**不參與** C1 的主判定（`verdict` 欄位不變）。report 在判定表下方顯示機制指標表。

## Acceptance Criteria
- [ ] 輸出新增 `mechanism_comparisons`（json/csv），schema 版本遞增，既有欄位不變。
- [ ] 門檻集中定義並註明 Round 2 §4.2；邊界案例測試（恰為 −$20、−0.15、CI 碰 0、block < 2）。
- [ ] report 的 md/json golden file 更新，並顯示「機制指標不參與主判定」。
- [ ] 兩套測試全綠。
