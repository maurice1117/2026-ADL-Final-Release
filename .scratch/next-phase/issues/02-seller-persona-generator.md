# 02: Seller persona 產生器與凍結

**Status:** resolved
**Blocked by:** None（persona 文字要先由使用者核准，計畫 §2.3、§6 第 2 項）
**依據：** 計畫 §2.3

## What to build
- 一個產生器：讀 item 檔，輸出 SP-A（k = 0.79）、SP-B（k = 0.70）、SP-C（無價格表）三份 persona 到 `personas/`。價格表每項的格式是「商品、成本、目標價」，目標價 = k × 價值無條件捨去到分。
- 用 `python -m adlresearch.registry register` 凍結登記（只新增 entry）。**登記要等使用者核准文字之後才做。**
- 一個檢查：對 E4–E7 的 item 檔，列出「編號與成本都和 E1 相同」的商品數，以及其中 E1 目標價高於該 economy 價值的數量（計畫 §2.3 的風險數字）。不讀 E2、E3、H1–H3。

## Acceptance criteria
- [x] assert：價格表正好 24 項；每個目標價 ≥ 1.1 × 成本；每份 persona ≤ 8,000 字元（計畫 §2.3）。
- [x] 測試中的預期目標價由程式從 item 檔算出，不手寫。
- [x] SP-A 與 SP-B 除了價格表的數字以外逐字相同；SP-C 等於 SP-A 去掉價格表與規則 1（測試）。
- [x] E4–E7 的碰撞檢查輸出和計畫 §2.3 的範圍一致（同成本 1–7 種、高於價值 0–2 種）；不一致就停下來回報。
- [x] 產生器不寫入 `agents/`。
- [x] 完整 pytest 通過。

## Comments

2026-12-21：使用者核准 R095、R096，並把本 ticket 轉為 ready-for-agent。GPU 執行仍要等使用者把里程碑寫入 `lab_caps.yaml`。
計畫 §2.3 的 persona 草稿隨 R096 一併核准，照草稿文字凍結登記；若使用者之後要改文字，用新名稱重新登記。

2026-12-21（實作 session）：完成，Status → resolved。
- 新模組 `adlresearch/sellerpersona.py`（`generate`、`collisions`、`register` 子命令）；目標價用整數分計算 floor(k × 價值)，測試用 Decimal 另算一遍比對。寫入 `personas/np_sp_a.md`、`np_sp_b.md`、`np_sp_c.md`（不寫 `agents/`，有測試）。
- 價格表 24 項、每個目標價 ≥ 1.1 × 成本、每份 ≤ 8,000 字元（1343／1343／634）、SP-A 表長 506 字元（計畫「約 505」）；SP-A 開頭與計畫範例逐字相同。SP-A／SP-B 只差價格表數字；SP-C = SP-A 去掉價格表區塊與規則 1。
- 已用 `python -m adlresearch.registry register` 的同一函式凍結（只新增 3 個 entry：`np_sp_a`、`np_sp_b`、`np_sp_c`，`experiments/frozen_registry.json` +18 行）。
- E4–E7 碰撞（SP-A，k = 0.79）：同編號同成本 2／1／5／7 種（E4／E5／E6／E7），E1 目標價高於該 economy 價值 0／1（P60）／1（P72）／2（P06、P40）；SP-B 全為 0。都在計畫 §2.3 的 1–7 與 0–2 範圍內（寫成 assert）。只讀 E1 與 E4–E7。
- 小提醒：SP-C 照計畫「刪規則 1 與價格表」，規則 2 的「without a matching row」措辭保留（沒有表時等於每個商品都適用），未改文字。
- 測試 `tests/test_np_seller_persona.py`。

2026-12-21（研究 session）：SP-C 改寫成獨立的四條規則，新檔 `personas/np_sp_c2.md`、registry 名稱 `np_sp_c2`（使用者核准）。原因：第一版照計畫字面「刪除規則 1 與價格表」產生，留下指向不存在表格的文字。`np_sp_c` 保留、不使用。對應測試改為 `test_sp_c_has_the_same_rules_without_any_table_reference`。
