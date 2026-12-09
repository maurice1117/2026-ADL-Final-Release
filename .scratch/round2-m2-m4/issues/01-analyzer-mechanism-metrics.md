# 01: analyzer 新增機制指標 M_miss、M_negbuy

**Status:** ready-for-agent
**Blocked by:** None (can start immediately)
**依據：** `refine-logs/EXPERIMENT_PLAN.md` Round 2 修訂 §4.2

## What to build
analyzer 對每個 buyer agent-market 多輸出兩個機制指標，讓 H1b（依 surplus 選品）可以被量測：
- **M_miss**：「錯過」回合佔該 agent 全部回合的比例。錯過 = 回合開始時的看板上，有一個 `in_stock > 0` 且該 agent `utility_of_next_unit` > 0 的品項，其 (下一單位效用 − 價格) 比該回合實際取得的 surplus 高至少 **$10**。實際取得的 surplus：成功 `buy_listed` 時為所買品項的 (下一單位效用 − 成交單價)，其他情況（wait、訊息、失敗的購買、接受報價以外的動作）為 0。下一單位效用缺 key 視為 0。
- **M_negbuy**：以 (下一單位效用 − 成交單價) < 0 買入的單位數（含下一單位效用為 0 的重複購買）。
資料來源是 `events.jsonl` 的 observation（需 `save_trajectories: true`）；沒有 events 時兩欄為 missing，不報錯。$10 門檻集中定義為常數並註明出處。

## Acceptance Criteria
- [ ] 兩欄出現在 `agent_markets.csv/json`，seller 列為 missing。
- [ ] 以合成 events 的單元測試：剛好差 $10、缺 key、wait 回合、失敗購買、qty > 1。
- [ ] **在 `runs/R011` 上重現 B1 分析**：B0 三人的錯過回合約 10–20 個（佔 30 回合）、TA 約 2–6 個；把實際數字與差異原因記在 Comments（`runs/` 不進 git，此項在本機驗證）。
- [ ] 既有 analyzer 欄位與輸出不變；兩套測試全綠。
