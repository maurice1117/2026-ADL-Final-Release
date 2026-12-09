# 06: M_miss 改為選品錯誤率；新增 M_fail、M_qv

**Status:** ready-for-agent
**Blocked by:** —
**依據：** Round 2 修訂 §0 D6、D7，§1「更正」，§4.2（2026-12-10）

## What to build
- `adlresearch/analyzer.py`：
  - `m_miss` 依 §4.2 新定義重寫。
    - 分母：成功買到、且購買當下該商品在 `utility_of_next_unit` 中 > 0 的回合（含 `buy_listed` 與 `accept_offer`）。
    - 分子：其中回合開始的看板上，另有一個 `in_stock > 0`、價格 ≤ 當下現金、`utility_of_next_unit` > 0 的品項，其 (下一單位效用 − 價格) 比所買品項的 (下一單位效用 − 成交單價) 高至少 $10 的回合。
    - 分母為 0 → 缺值（None）。
    - 重複購買、失敗的購買、wait 都不計。
  - 新增 `m_fail`：失敗的 `buy_listed`／`accept_offer` 次數 ÷ 這兩種呼叫的總次數。沒有呼叫 → None。
  - 新增 `m_qv`：成功買入的單位中，屬 `quality_varies` 商品的比例。品質資訊取自 situation 的 `market_overview`，或 market_start 的 schema。沒有買入 → None。
  - 新欄位接在 `METRIC_COLUMNS` 最後，既有欄位順序不變。
  - 機制指標的價值一律用 `utility_of_next_unit` 原值，不做品質折扣（§4.2）。
- `adlresearch/metrics.py`、`adlresearch/report.py`：把 `m_fail`、`m_qv` 接入 ticket 02 的機制成對比較，只報告差與 CI，不設門檻。
  - `m_miss` 門檻不變（≤ −0.15 且 CI 不含 0）。
  - schema 版本遞增；golden file 更新，並在 Comments 說明 diff。

## Acceptance Criteria
- [ ] 單元測試涵蓋：
  - 恰為 $10；
  - 重複購買不進分母；
  - 失敗購買不進分母、但進 `m_fail`；
  - `accept_offer`；
  - 買不起的品項不算替代；
  - 分母為 0；
  - qty > 1；
  - `quality_varies` 計數。
- [ ] **在 `runs/R011`（e0_m0）上重現 §1「更正」表**：
  - B0 r1/r2/r3 的 `m_miss` = 3/8、7/17、4/10；
  - TA 的分子為 0–2；
  - `m_fail` B0 每人約 11 次失敗；
  - 實際數字記在 Comments。`runs/` 不進 git，此項在本機驗證。
- [ ] report 顯示 `m_fail`、`m_qv`，並標明「描述性，無門檻」。
- [ ] 兩套測試全綠。

## 不做
不改 M_dup、M_negbuy 的定義；不碰 `adlresearch/diag*`（ticket 07）、runbook、persona。

## Comments
