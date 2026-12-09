# 第一輪研究交接摘要（M1 完成，2026-12-09）

詳細內容見 [BASELINE_REPORT.md](BASELINE_REPORT.md)、[FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)、[EXPERIMENT_TRACKER.md](EXPERIMENT_TRACKER.md)，以及 `research-wiki/` 裡的 `exp:r010`–`exp:r012`、`idea:*`、`gap_map.md` G1–G3。

## 狀態
- **M1 已完成**：R010（seller）、R011（buyer）、R012（SFT smoke）。
- **只跑了 B0**，也就是 base model（identity adapter）加上一句話的官方 persona。B1–B3 都還沒評估，所以 persona 和 SFT 的效果、兩者的交互作用，目前**都沒有資料**。
- 算力：共用 **3.35 GPU-h**（R010 2.00、R011 0.77、R012 0.58），剩下約 21.7 GPU-h。全部在實驗室的 RTX 3090 上跑，使用者同意這次不用 Colab。

## 目前最好的 Baseline
- 這一輪只有 B0，所以「最好」就是 B0 本身，沒有其他組可以比較。
- seller B0：平均 $240/市場，和 TA 的分數範圍差不多。
- buyer B0：平均 −$30/市場，明顯低於 TA。

## Fact（已驗證）
1. **格式不是瓶頸。** B0 兩個角色的失敗呼叫都是 0，F1（格式）都是 0/3。
2. **buyer 虧錢是因為重複購買，不是出價太高。**
   - 3 個 buyer 都有重複購買（F4 = 3/3）。
   - 溢價都是 0。
   - 浪費的現金排序和 surplus 的排序完全相反。
3. **buyer 需要的資訊每一回合都看得到。** 觀察裡直接有 `units_bought` 和 `utility_of_next_unit`。
4. **buyer 有錢卻沒買滿需求。** 還剩 $179–348，但有 $300–529 的需求沒買到。
5. **SFT 的流程走得通。**
   - 訓練約 1,600 tok/s，顯存峰值 16 GB。
   - adapter 檢查和官方 `check_lora` 都沒有錯誤。
   - 用 vLLM 載入後，8 個 prompt 的輸出都和 base model 不同，8 個工具呼叫都能正確解析。
6. **LoRA 沒有覆蓋 24 層 linear-attention 的投影層。**
7. **每個市場要 44–52 分鐘**，超過 40 分鐘的 gate。
8. **TA 錨點不穩定。** buyer 兩個錨點只差 $2–15，而且錨點會隨對手組成移動。

## 已確認的模型能力限制
（只針對 base Qwen3.5-4B、thinking 關閉）
- **能做到的：** 穩定呼叫工具、不用高於價值的價格買進、seller 定價合理。
- **做不到的：** 依照觀察中的持有狀態停止重複購買。
- **注意：** 這是 n=3、單一 economy 的結果。

## Hypothesis（尚未驗證）
- H1：寫清楚規則的 persona，可以大幅減少 buyer 的重複購買（`idea:strategy-persona-v1`）。
- H2：用官方資料做 SFT，可能修好格式，但會傷害 buyer 的策略（`idea:official-sft-r16`）。
- 沒買滿需求有一部分是策略問題，不全是預算被重複購買吃掉。
- R011 的 TA seller 賺比較多，是因為 B0 buyer 重複購買，把現金轉移給了 seller。

## 成功與失敗的實驗
- **R012：成功。** 證明 SFT 流程可行，但沒有證明 SFT 有效。
- **R010、R011：部分成功。** 都跑完並產出了指標，但時間 gate 沒過。
- 目前沒有失敗的 idea，兩個 idea 的結果都是 pending。

## 已做的決定（2026-12-09）
1. **判定規則改為美元差。** 主判定指標從錨點分數差改成同一個 block 的 raw 美元差，門檻是 |Δ| ≥ $20/市場，而且 95% CI 不含 0。錨點分數保留作為參考。這是在 B1 有任何結果之前改的，已記錄在 EXPERIMENT_PLAN §3.6。
2. **M1 改在實驗室 3090 上跑**，是 AGENTS.md #12「正式實驗在 Colab 上跑」的例外，使用者已同意。

## Open Question
1. B0 buyer 重複購買時，`private_state` 寫了什麼？是誤判持有數量，還是忽略了 `utility_of_next_unit`？
2. 在每個市場約 50 分鐘、buyer 的 SD 約 $114 的情況下，M4 要多少個 economy 才偵測得到 $20 的差距？粗估 buyer 要約 250 個 block，已超過「超過 3 個 economy 就先回報」的門檻。
3. 實驗室 3090 的時數要不要算進 25 GPU-h 的上限？
4. M3 怎麼抽樣？要不要替 linear-attention 層加 LoRA？
5. F5（被訊息誤導）、F7（其他）還沒有人工標註。

## 下一輪值得探索的方向（依證據強度排序）
1. **M2/B1：寫 buyer 狀態追蹤的 persona 規則。** 證據最強，而且不需要 GPU。
2. **在跑 B1–B3 之前，先決定 M4 的規模和預算。** 這是結論能不能成立的前提。
3. **M3：抽樣後的 SFT，對 buyer 是幫助還是傷害。**

## 下一輪開始前需要使用者決定的事
- M2 是否開始。
- 3090 的時數是否計入預算上限。
- M4 的規模，以及 buyer 樣本數不足要怎麼處理。
- M3 的抽樣比例，以及是否替 linear-attention 層加 LoRA。

## 程式與來源
- **實驗設定：** `experiments/R010_seller.yaml`、`experiments/R011_buyer.yaml`、`training/configs/sft_round1.json`
- **工具：**
  - `adlresearch/materialize.py`：執行
  - `adlresearch/analyzer.py`：失敗分類
  - `adlresearch/metrics.py`：成對比較，**還沒改成用美元差判定**
  - `adlresearch/sft_run.py`
- **引擎中 buyer 的觀察：** `adlmarket/market.py:856`；超出需求的購買：`adlmarket/config.py:341`
- **結果檔：** 只存在實驗室電腦的 `~/adl/runs/` 和 `~/adl_work/sft/`，本機沒有複本。
- **文獻（wiki）：** xia2024（buyer 比較難）、bansal2025（先提案偏誤）、laskar2026、agentflan、fireact（agent SFT）。
