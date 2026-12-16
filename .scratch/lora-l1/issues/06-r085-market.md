# 06: R085 市場驗證 E4（GPU，⛔ 待授權）

**Status:** done（底線通過，2026-12-16）
**Blocked by:** 05（G-E = GO）
**依據：** 計畫 §3.2、§7.5

## What to build
- 以 `adlresearch.itemgen` 產生 E4（seed 104），登記 hash（`holdout: false`）；只用於本 run。
- 2 個市場，對稱席位交換（先確認規格允許固定座位）。
- 追蹤 no_stock rate、連續 no_stock、successful purchase rate 等（計畫 §7.5）；no_call ≤ 20% 底線。

## 2026-12-16 實作（CPU；GPU 執行尚未批准）
- E4：`scenarios/generated/items_E4.json`（itemgen seed 104，ITEMS.md 規則檢查通過），在 `experiments/frozen_registry.json` 登記為 `E4`，`holdout: false`，sha256 `41db4e87…965f`。
- config：`experiments/R085a_l1_market.yaml`、`R085b_l1_market.yaml`（各宣告 1.0 GPU-h）。
- 程式：`adlresearch/l1market.py`（`check`／`analyze`）；測試 `tests/test_l1market.py`（15 個）。
- 「規格允許固定座位」的確認：沿用 R045 的 `seat_name` 機制。引擎的座位只由 agent id 與 seed 決定；本機 dry-run 兩個 run 的座位計畫完全相同，L1／B0 的席位組正確交換。
- mock 引擎（LLM 不看 LoRA）跑兩個 run：每組數字剛好隨席位交換，席位平衡的 L1 − B0 = 0。這驗證了交換設計可以消掉席位效應；mock 下兩個席位組本身差 $19。
- 計畫沒寫、由程式決定的地方（請使用者確認）：
  1. 市場 seed 用 0（計畫只寫 E4 的 itemgen seed 104）；
  2. 席位組名稱 `SA`／`SB`，各 3 人；
  3. no_call 底線用兩個 run 的 L1 決策合計（≤ 20% 通過，含等號）；
  4. 市場版 stale-copy：買了目前不在效用表、且 id 出現在引擎顯示的歷史中模型自己文字裡的商品。L1 幾乎不輸出文字，所以另外報「不在效用表的購買」次數作為可比較的量；
  5. 錨點分數用引擎自己寫的 `standings.json`（同一個市場的 3 個 TA persona，補位複本併入 p1）；
  6. L1 adapter 放在 repo 內 `runs/sft/R083_buyer_full/adapter`，config 釘目錄 hash（= R084 manifest 的記錄）。
- runbook §7g。
- 2026-12-16：使用者同意上述 6 點，並**批准 R085**（R085a、R085b 各宣告 1.0 GPU-h；L1 已用 6.276 / 12.0）。
- 2026-12-16 R085 完成（`5b68a51`，1.182 GPU-h，工程檢查 9/9）：**底線通過，L1 可提交**。L1 no_call 0；席位平衡 surplus L1 − B0 = +$63.3（+95.0、+31.6）；L1 qty>1 與不在效用表的購買都是 0；L1 no_stock 率略高（0.40／0.47 vs 0.38／0.35）。細節見計畫 §14.4、`runs/R085_analysis/summary.md`。
