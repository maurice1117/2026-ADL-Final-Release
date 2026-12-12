# 02: 完整指標計分

**Status:** resolved
**Blocked by:** 01
**依據：** 計畫 §5.1–§5.3（已登記，不得修改）

## What to build
- 每一筆生成都依已登記的定義計分：M1、M2、M3、X1、X2、X3、W_unl，以及只描述用的指標（G-loop 的 M1、G-late 的 wait 比例、降價幅度、token、工具比例、依 agent 分開的 M1–M3）。
- M2 同時輸出分母（上架行動數），以符合計畫 §10 第 5 點。

## Acceptance criteria
- [x] M1：只要 `set_price` 或 `make_offer` 所指的商品在**當前 observation** 的 stock 為 0，就計入；分母是全部生成（測試）。
- [x] M2：百分位用平均名次處理同分（1 = 最高）；只計入對「持有中且從未掛價」商品的 `set_price`（測試含同分與分母為 0 的情況）。
- [x] M3：只計入有庫存、且價格**嚴格低於**自己在當前 board 上掛價的 `set_price`（測試含「自己沒掛過價」的情況）。
- [x] X1：指定 `grade: low` 時，用低品級成本判斷是否低於成本（測試）。
- [x] X2：沒有 tool call、解析失敗、不是 seller 的工具、未知商品、價格不是正數、qty < 1，都算無效（測試）。
- [x] X3：只計算 S2a 的 `set_price`／list 中位數。
- [x] 定義和計畫 §5 逐項對照；發現不一致時停下回報，不自行解釋。

## Comments

2026-12-13（Sonnet）：完成。`adlresearch/seller_replay.py`（ticket 02 區段）、`tests/test_seller_replay.py`（共 17 個測試全過）。
- 在 R010 上用「重播錄到的行動」跑 1,080 筆：M1 命中 15×4 = 60 筆、G-late 的 wait 比例 12/36，都與計畫 §4 的已知錄到行為一致。
- **需要使用者確認的詮釋（計畫 §5 沒寫清楚；程式已選保守做法，登記文字未動）：**
  1. M2 在「只有 1 個候選商品」時百分位 = 0/0。R010 的 57 個 G-unlisted context 中有 3 個（r1 tick 18、r2 tick 18、r3 tick 21）正好只剩 1 個候選。現做法：這種生成**不計分**，另列 `m2_single`。替代：記為 1.0。
  2. M2 的 context 值 = 該 context 內「有計分的上架生成」的平均；某 persona 在某 context 完全沒有計分上架時為 None，配對差只用兩邊都有值的 context（03 會報 n_pairs）。
  3. X1 只計引數合法的呼叫（不合法的已算 X2，避免重複）。
  4. 基礎設施失敗的生成不計分，只計入 §6 的 < 1% 條件。
