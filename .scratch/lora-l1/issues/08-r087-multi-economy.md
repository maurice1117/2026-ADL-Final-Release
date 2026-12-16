# 08: R087 多 economy 閉環評估（GPU，⛔ 待授權）

**Status:** 程式完成（2026-12-16）；等使用者批准 GPU 執行
**依據：** `refine-logs/L1_PRE_FREEZE_PRIORITIES.md` §2；設計沿用 R085（計畫 §7.5、ticket 06）

## 實驗登記
- **Hypothesis**（描述性）：R085 在 E4 看到的 L1 − B0 席位平衡差（+$63），在其他 economy 也是正的。
- **Baseline**：B0 = identity LoRA ＋ persona_1，同一個市場、交換座位。
- **Variables**：
  - economy：E5（itemgen seed 105）、E6（seed 106），登記 `holdout: false`，只用於市場評估、不得當訓練資料；
  - adapter：L1（R083，Champion）／B0。
- **Metrics**：
  - 與 R085 相同；
  - 新增 buy_listed 的 no_stock 分類：搶購、其中被 TA 買走、其中目標是自己的最佳、看板上沒有、看板顯示 0、重買。
- **Compute**：4 個 run，各宣告 1.0，預估實際約 2.4 GPU-h。目前上限 12.0、已用 7.458，在上限內。
- **Success criteria**：
  - 工程 9 項（與 R085 相同，按每一對檢查）；
  - 底線：4 個 run 合計的 L1 no_call ≤ 20%；
  - 研究：只描述。
- **分段 gate：無**。理由：surplus 是高雜訊指標；每個 run 本身就是可用的資料單位。

## 實作
- `adlresearch/l1market.py` 參數化為 study：`STUDIES = {R085: {E4}, R087: {E5, E6}}`、`ECONOMIES`。
  - `check --study R087`、`analyze --study R087`。
  - 輸出包含每個 run、每個 economy 的席位平衡，以及全部 run 的平均。
- 新增 `stockout_breakdown`。對 R085 重算的分類與根因分析腳本完全一致：
  - L1 搶購 75、被 TA 買走 56、目標是最佳 66、看板上沒有 1；
  - B0 搶購 51、看板上沒有 12、重買 1。
- R085 的 `analyze` 重算結果與 `runs/R085_analysis` 相同（差 < 1e-9），只多了 no_stock 分類。
- configs：`experiments/R087{a,b,c,d}_l1_market.yaml`；economy：`scenarios/generated/items_E5.json`、`items_E6.json`。
- 測試（`tests/test_l1market.py`，新增 9 個）：
  - 登記數字；
  - E5／E6 與 itemgen 產出逐位元組相同，且登記為非 holdout；
  - 4 個 config 通過座位規則；
  - 拒絕錯的 economy、反過來的座位、不成對的組合；
  - no_stock 分類（人工序列）；
  - 每個 economy 與整體的差值；
  - 引擎 dry-run 座位計畫相同且已交換；
  - mock 4 個 run，每個 economy 的席位平衡差 = 0。
- runbook §7h。
