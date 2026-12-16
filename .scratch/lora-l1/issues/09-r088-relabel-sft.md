# 09: R088 搶購感知的重新標籤 SFT（GPU，2026-12-17 使用者批准）

**Status:** 訓練段程式完成（R088D 資料集 + `sft_run --mode relabel`）；G-1（R088E）與 G-2（R088a–f）程式待寫
**依據：** 計畫 §7.7；`refine-logs/L1_PRE_FREEZE_PRIORITIES.md` §1、§3；R087 缺貨分類
**使用者決定（2026-12-17）：** 啟動 R088；實驗室 `lab_caps.yaml` 的 L1 上限改為 25.0（使用者自己改）

## 實驗登記
見計畫 §7.7（Hypothesis H-L1c、Baseline R083／B0、只改標籤規則、G-1 有 gate、G-2 只描述）。

## 實作（訓練段）
- `adlresearch/l1audit.label_oracle(..., allow=None)`：可限制候選；不給 `allow` 時行為不變。
- `adlresearch/l1data`：
  - `--label-rule avoid_contested`（資料集 R088D）：`label_avoid_contested`、`is_contested`（看板 in_stock ≤ 1 的 listing；offer 永不算）、`board_stock`。
  - Q10 `compare_base`：sample id、tools、messages、split、persona、類別都等於 R081；target 只在改標的列不同。Q10 不過 → G-B INVALID。
  - `relabel_stats`：每個 split 的 contested／relabeled／沒有替代／放棄的 net。
  - 舊規則重建與 `runs/R081` 逐筆相同（去掉 tokcheck 加的 `meta.tokens` 後）。
- `adlresearch/sft_run --milestone L1 --mode relabel`：run id R088，預設資料 `runs/R088D`。
  - 必須 `--approved-full`、`--l1-config`、明寫 `--declared-gpu-h`。
  - R088D 的 `quality.json` 必須是 run_id R088D、G-B PASS，train／val 的 hash 必須等於 G-B 看到的；任一不符就拒絕，不寫 manifest。
- 測試：`tests/test_l1.py` 新增 4 個（規則、offer、沒有替代、Q10／統計），`tests/test_l1_gate2.py` 新增 2 個（R088 拒絕條件與訓練參數、CLI）。

## 資料集（本機 build，tokcheck 在實驗室跑）
- build hash：train `sha256:2aa1be17446ed9aeb1775f43a29aae5fbab088f6bcdca03c1a9c9d8cfeefa277`、val `sha256:a65f3525f68edb3152670299b6a2d6859163a76dc862cdf1ac37345f16bf4018`（tokcheck 會寫入 `meta.tokens`，之後 hash 會變）。
- train 882 筆：contested 269、改標 268、沒有替代 1，平均放棄 $8.09；val 297 筆：contested 85、改標 84。

## 待做
- G-1：`l1eval` 參數化（3 個 adapter：B0、R083、R088；只跑主評估 120 × k=3），加上 contested 規則遵守率（描述）。
- G-2：`l1market --study R088`，6 個 config（R085a/b、R087a–d 的複本，L1 席位換成 R088）。
