# 02: 完整指標計分

**Status:** ready-for-agent
**Blocked by:** 01
**依據：** 計畫 §5.1–§5.3（已登記，不得修改）

## What to build
- 每一筆生成都依已登記的定義計分：M1、M2、M3、X1、X2、X3、W_unl，以及只描述用的指標（G-loop 的 M1、G-late 的 wait 比例、降價幅度、token、工具比例、依 agent 分開的 M1–M3）。
- M2 同時輸出分母（上架行動數），以符合計畫 §10 第 5 點。

## Acceptance criteria
- [ ] M1：只要 `set_price` 或 `make_offer` 所指的商品在**當前 observation** 的 stock 為 0，就計入；分母是全部生成（測試）。
- [ ] M2：百分位用平均名次處理同分（1 = 最高）；只計入對「持有中且從未掛價」商品的 `set_price`（測試含同分與分母為 0 的情況）。
- [ ] M3：只計入有庫存、且價格**嚴格低於**自己在當前 board 上掛價的 `set_price`（測試含「自己沒掛過價」的情況）。
- [ ] X1：指定 `grade: low` 時，用低品級成本判斷是否低於成本（測試）。
- [ ] X2：沒有 tool call、解析失敗、不是 seller 的工具、未知商品、價格不是正數、qty < 1，都算無效（測試）。
- [ ] X3：只計算 S2a 的 `set_price`／list 中位數。
- [ ] 定義和計畫 §5 逐項對照；發現不一致時停下回報，不自行解釋。

## Comments
