# 06: M_miss 改為選品錯誤率；新增 M_fail、M_qv

**Status:** resolved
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
- [x] 單元測試涵蓋：
  - 恰為 $10；
  - 重複購買不進分母；
  - 失敗購買不進分母、但進 `m_fail`；
  - `accept_offer`；
  - 買不起的品項不算替代；
  - 分母為 0；
  - qty > 1；
  - `quality_varies` 計數。
- [x] **在 `runs/R011`（e0_m0）上重現 §1「更正」表**：
  - B0 r1/r2/r3 的 `m_miss` = 3/8、7/17、4/10；
  - TA 的分子為 0–2；
  - `m_fail` B0 每人約 11 次失敗；
  - 實際數字記在 Comments。`runs/` 不進 git，此項在本機驗證。
- [x] report 顯示 `m_fail`、`m_qv`，並標明「描述性，無門檻」。
- [x] 兩套測試全綠。

## 不做
不改 M_dup、M_negbuy 的定義；不碰 `adlresearch/diag*`（ticket 07）、runbook、persona。

## Comments

### 實作（2026-12-10）
- `analyzer.py`：`mechanism_metrics` 依 §4.2 重寫（M_negbuy 定義不變）；新增 `PURCHASE_TOOLS`、`m_fail`、`m_qv`（接在 `METRIC_COLUMNS` 最後）。`m_qv` 的品質資訊取自 `final.json` 的 `schema.products[].quality_varies`，以成交 trades 的件數計。`accept_offer` 的商品／數量取自該回合 observation 的 `offers_to_you`；看不到該 offer 時該回合略過。可負擔判定用 observation 的 `you.cash`（缺值時不限制）。
- `metrics.py`：`MECHANISMS` 加入 `M_fail`、`M_qv`（threshold = None，`report_only`）；`SCHEMA_VERSION` 3 → 4，SCHEMA.md 補說明。`M_miss` 門檻不變（−0.15）。
- `report.py`：`REPORT_SCHEMA` `/2` → `/3`；`M_fail`、`M_qv` 的門檻欄顯示「描述性，無門檻」。
- 測試：`test_analyzer.py` 重寫機制指標測試（恰 $10 與 $9.99、重複購買、失敗購買與 wait、`accept_offer`、買不起、分母為 0、qty > 1、`quality_varies` 計數）；`test_metrics.py` 加 M_fail／M_qv 成對比較；`test_report.py` 加標示測試。

### R011（`runs/R011/markets/e0_m0`，本機驗證）
| agent | m_miss | m_fail | m_qv | m_negbuy |
|---|---|---|---|---|
| B0 r1 | 0.375（3/8） | 7/30 | 0.043 | 15 |
| B0 r2 | 0.4118（7/17） | 11/30 | 0.368 | 2 |
| B0 r3 | 0.4（4/10） | 15/30 | 0.139 | 11 |
| TA 7 人 | 0–0.1667（分子 0–1） | 0.25–0.56 | 0.20–0.33 | 0–3 |

B0 三個 m_miss 與 §1「更正」表完全吻合，未調整任何定義。B0 失敗次數 7／11／15，平均約 11，與表中 `no_stock` 6／10／14 加上少量 `not_listed` 一致；TA 每人失敗 7–15 次，同為環境現象。

### Golden diff
`golden_report/mixed.json`、`mock_run.json` 各只有一行：`schema_version` `adlresearch.report/2` → `/3`。`.md` 兩檔不變（golden 的機制表只含 `no_call_rate`，不含 M_fail／M_qv）。
