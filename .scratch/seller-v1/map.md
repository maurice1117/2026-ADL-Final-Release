# Seller V1（R090）— map

計畫：`refine-logs/EXPERIMENT_PLAN_SELLER_V1.md`。研究內容以計畫為準；ticket 與計畫不一致時，以計畫為準並回報。
§5–§6 已登記（sha256 `724fa6c6…25a6929`），**任何 ticket 都不得修改**。
授權：只寫程式與測試（CPU）。GPU 執行要等使用者另外放行，並由使用者在 `lab_caps.yaml` 寫入 `SR-V1`。

## Tickets
| # | 標題 | Blocked by |
|---|---|---|
| 01 | Seller 重播的最小可行路徑（CPU） | — |
| 02 | 完整指標計分 | 01 |
| 03 | 統計與判定 | 02 |
| 04 | 實驗室執行路徑 | 01 |
| 05 | 實驗室 runbook | 03、04 |

## Decisions so far
- 2026-12-13：grill 結論 Q1–Q13、R1（刪除 wait 規則）、F1（凍結 `sr_s2a`、`sr_s2b`）、G1（§5–§6 登記），見計畫 §0。commit `eb6ad1f`。
- 2026-12-13：使用者核准 5 張 ticket 的拆法。
- 2026-12-13：01 完成：90/90 重建、分組 90/57/36/12、1,080 筆替身生成跑通（`adlresearch/seller_replay.py`）。
- 2026-12-13：02 完成：M1–M3、X1–X3、W_unl、描述指標與 M2 分母；M2 的 n=1 與 context 平均需使用者確認（見 02 Comments）。
- 2026-12-13：03 完成：bootstrap、§6 判定、JSON/Markdown 報告（28 個測試）。
- 2026-12-13：04 完成：prepare/precheck/run/summarize CLI、SR-V1 gate、resume（36 個測試）；TA 次要描述未實作。prefill-only 估計 1.00 GPU-h。
- 2026-12-13：05 完成：runbook 在 LAB_3090_RUNBOOK.md §8，mock 端到端跑通；sha 與 SR-V1 待使用者 push/寫入。

## Open
- 計畫 §11 第 4 項：`SR-V1: 1.5` 由使用者寫入 `lab_caps.yaml`。
- ~~計畫 §11 第 5 項~~：2026-12-13 使用者決定刪除 TA context 次要描述（計畫 §12 修訂 2）。
- 截止：12/17 前沒有結果，seller 上 B0 × 3（計畫 §8）。
