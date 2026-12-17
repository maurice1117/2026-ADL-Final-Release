# 09: R088 搶購感知的重新標籤 SFT（GPU，2026-12-17 使用者批准）

**Status:** done（2026-12-17）。R089 G-1 GO；R088a–f 底線通過；對 R083：no_stock 26.9% vs 34.4%、surplus 137.5 vs 137.3（持平）。Champion 由使用者在 12/19 決定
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

## G-1（R089，`adlresearch/l1gate1.py`）
- run id 改為 R089（config 的 run id 規則 `R\d{3}[a-z]?` 不允許 R088E；小寫 e 又會和 G-2 的 R088e 撞名）。設計不變。
- R084 的主評估 120 個 context（selection hash 與 R084 相同）× k=3 × {B0, R083, R088} = 1,080；seed 與 R084 相同。
- G-1 = `l1eval.gate_e` 的第 1–5 條（R088 − B0，門檻不變）＋ R088 的 V 不比 R083 低超過 3 pp。描述：R083 − B0、R088 − R083、cluster bootstrap、對 B0 的 safety review、contested context 的選擇比例。
- R088 adapter 的 safetensors hash 必須等於 `runs/R088/manifest.json` 記錄的值（不寫死）；R083 沿用 R084 的檢查。
- 測試 `tests/test_l1gate1.py` 6 個（含假模型的端到端：prepare → precheck → run → summary → resume）。
- 用 R084 的生成重算（R083 − B0）：D −0.278、V +0.122，與 R084 相同；R083 在 38 個 contested context 有 96.5% 買了 contested listing。

## G-2（R088a–f，`l1market --study R088`）
- `STUDIES["R088"]`：E4 R088a/b、E5 R088c/d、E6 R088e/f；`R088_BASE` 對應 R085a/b、R087a–d。
- `make-r088 --adapter-sha <目錄 hash>`：由 base config 產生，只改 run id、L1 adapter（路徑與 hash）與文字中的 R083；測試確認其他欄位完全相同。
- `R088_ADAPTER_SHA256` 在 adapter 回來後才填；未填前 `check` 拒絕。
- `check --study R088` 要求 `runs/R089/summary.json` 的 G-1 = GO。
- `analyze --study R088` 加上逐 run 對 R083（no_stock 率、購買成功率、搶購次數、surplus、grade）與每個 economy 的席位平衡 surplus 差。
- 測試 `tests/test_l1market.py` 新增 4 個。

## adapter 回來後（本機）
1. 解開 `adl_return_r088*`，核對 `runs/R088/manifest.json` 的 adapter hash。
2. 計算 adapter 目錄 hash（與 R083 的 `4ac4791a…` 同一個函式 `hash_path`），填入 `R088_ADAPTER_SHA256`，`make-r088` 產生 6 個 config，跑測試，commit、push。
3. 給實驗室指令：G-1 → GO 才 G-2 → 打包。

## 結果（2026-12-17）
- R089（G-1）：GO，1.134 GPU-h；`runs/R089/summary.md`。contested context 中 R088 改買不會被搶的替代 98.2%（R083 3.5%）；V 1.000（與 R083 相同）。
- R088a–f（G-2）：底線通過（no_call 0/540）、工程 9/9、4.054 GPU-h；`runs/R088_analysis/summary.md`。
- 對 R083（同配置、跨 run，描述）：no_stock 26.9% vs 34.4%（5/6 較低）；surplus 137.5 vs 137.3（3/6 較高）；grade 2.60 vs 2.14；R088 在 5/6 run 高於 TA buyer 平均（76.6）。
- 帳本：L1 18.651／25.0。
