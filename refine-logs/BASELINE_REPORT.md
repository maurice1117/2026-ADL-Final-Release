# Round 1 Baseline 報告：M1（R010、R011、R012）

日期：2026-12-09。範圍：M1 pilot（EXPERIMENT_PLAN §5）。失敗行為的細節見 [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)。

## 0. 先講結論：這一輪能回答什麼

**目前只跑了 B0。B1、B2、B3 都還沒有評估。**

- 實驗計畫的 M1 本來就只包含 B0：先量 baseline、成本和變異，再決定完整矩陣要多大。
- B1 要等 M2 寫好 persona v1 才能跑；B2、B3 要等 M3 的 SFT。
- 所以使用者提出的問題 1–4（B0–B3 的差異、persona 效益、SFT 效益、交互作用）**這一輪沒有資料可以回答**。本報告不會根據 B0 去推測這些數字。
- 能回答的是：
  - B0 本身的表現和失敗行為（RQ0）
  - buyer 和 seller 的差異（RQ4，只有初步結果）
  - 量測的穩定性和成本
  - SFT pipeline 能不能走通（R012）

## 1. 資料來源

| 項目 | 來源 | 備註 |
|---|---|---|
| R010（seller）、R011（buyer） | 實驗室 RTX 3090 的 `runs/R010`、`runs/R011` | 包含 `manifest.json`、`standings.md`，以及 `analysis/failure_distribution.json`、`agent_markets.csv` |
| 指標彙整 | `runs/M1a_metrics/result_summary.md` | seed 20260101，bootstrap 2000 次 |
| R012（SFT smoke） | `runs/R012_sft_seller_smoke/manifest.json`、`~/adl_work/sft/R012_seller_smoke/*` | |
| 實驗設定 | `experiments/R010_seller.yaml`、`experiments/R011_buyer.yaml`、`training/configs/sft_round1.json` | |
| 計畫與預先登記的判定規則 | `refine-logs/EXPERIMENT_PLAN.md` §2、§3.6、§8 | |

- 上面的結果檔都存在實驗室那台電腦上，本機沒有複本。本報告的數字是使用者在對話中貼上的輸出。
- 這個 repo 沒有 `metrics.json` 或 `results.csv`。對應的檔案是上表列的 `result_summary.md`、`failure_distribution.json` 和 `agent_markets.csv`。
- 本報告沒有讀取完整的 trajectory log。

### 實驗設定（三個實驗相同的部分）
- 實驗方式：
  - 模型是 Qwen3.5-4B，thinking 關閉。
  - E1 經濟（`items_example.json`）、1 個 economy、`rotate: false`、`repeats: 1`。
  - 對手是 TA 的 LoRA，每個 TA 有 3 個 persona。
- B0 的定義：
  - **B0 = example_student 的 identity adapter，等同 base model。**
  - persona 是官方範例的一句話。例如 buyer 的 persona 是「careful buyer: compare sellers and buy only below what an item is worth to you」。
  - 每個角色 3 個複本（r1、r2、r3），**每個複本只跑 1 個 agent-market**。

## 2. 已驗證的事實

### 2.1 B0 的分數

| 角色 | run | 市場數 | B0 各複本的 raw $（r1 / r2 / r3） | 平均 | 複本間 SD | 錨點分數（複本平均） | 和 TA 的差 |
|---|---|---|---|---|---|---|---|
| seller | R010 | 2 | 239.58 / 193.06 / 288.35 | 240.3 | 47.65 | **1.307** | +$110.5 |
| buyer | R011 | 1 | −24.53 / 80.29 / −146.58 | −30.3 | 113.54 | **−6.378** | −$152.8 |

seller 的 raw 是利潤，buyer 的 raw 是 surplus，單位都是每個市場的美元。

| 角色 | run | TA 錨點：P10 raw → 0.15 | TA 錨點：P80 raw → 0.85 | 兩個錨點的間距 |
|---|---|---|---|---|
| seller | R010 | −61.00（ta_seller_p3，se 115） | 121.35（ta_seller_p2，se 89） | $182.4 |
| buyer | R011 | 107.38（ta_buyer_p2） | 122.14（ta_buyer_p1） | **$14.8** |
| buyer（R010 的對手） | R010 | 177.16 | 179.31 | **$2.2** |
| seller（R011 的對手） | R011 | 205.89 | 226.12 | $20.2 |

### 2.2 格式和 Tool Calling
- B0 的 failed calls（沒有合法工具呼叫，或模型伺服器沒有回應）：seller 和 buyer 都是 **0**。
- 全場（包含 TA）：R010 的 900 個 turn 中只有 2 次，R011 的 450 個 turn 中只有 1 次。
- F1（格式錯誤或沒有呼叫工具）：B0 兩個角色都是 0/3。
- **計畫的 M1→M2 gate 規定「B0 的 `no_call` 超過 20% 就代表格式是第一瓶頸」。這一項沒有觸發。**

### 2.3 成本和時間（計畫 §6.4 預估要校正）

| run | 宣告的預算 | 實際 GPU-h | 牆鐘時間 | 每個市場的時間 |
|---|---|---|---|---|
| R010 | 1.0 | 2.00（其中 0.26 是兩次失敗的 session） | 完成的那次 6259 秒 | **約 52 分鐘** |
| R011 | 0.6 | 0.77 | 2764 秒 | **44.4 分鐘** |
| R012 | 1.0 | 0.58 | 2079 秒 | — |
| **M1 合計** | 2.6 | **3.35** | | |

- 計畫原本預估每個市場 15–30 分鐘，實際大約 **44–52 分鐘**。
- 這觸發了計畫 §8 的停止條件：「M1 單一市場超過 40 分鐘 → 停止，重新估算預算」。
- 使用者已經決定繼續跑完 M1，但 M3 和 M4 開始前必須重新估算預算，見 §5。

### 2.4 SFT pipeline（R012，seller smoke，30 step）

| 檢查項目 | 結果 |
|---|---|
| Gate 1：prefix 檢查 | 通過 |
| linear-attention kernel | fla 0.6.1 和 causal-conv1d 1.7.0 都能 import。但 transformers 的 `fast_path` 旗標讀不到，「已啟用」是由能 import 推定的 |
| chunked CE 和模型自己算的 loss | rel_err 0 |
| 訓練速度 | 約 1,600 tok/s；顯存峰值 16.0 GB（3090 共 24 GB）；每個 step 約 32–42k token |
| adapter | r16、α32、256 個 tensor、85 MB；我們的檢查和官方 `check_lora` 都沒有錯誤 |
| Gate 2：vLLM 載入測試 | 8/8 的輸出和 base model 不同，parse 8/8 |
| loss | 30 個 step 都在 0.42–1.05 之間跳動，沒有明顯趨勢。smoke test 的設計本來就不是用來看收斂 |

**pipeline 確認可以走通**（計畫 §8 的「SFT smoke 失敗就停止」沒有觸發）。這一輪**還沒有任何 SFT 模型在市場中被評估過**。

## 3. 逐題回答

| # | 問題 | 回答 | 證據強度 |
|---|---|---|---|
| 1 | B0–B3 的表現差異 | **沒有資料**，只跑了 B0。`M1a_metrics` 的 8 個成對比較都是「0 個 block，無法區分」，這是預期中的結果，不代表沒有差異 | — |
| 2 | Persona 帶來多少改善 | **沒有資料**，B1 還沒跑，而 persona v1 是 M2 的產出 | — |
| 3 | SFT 帶來多少改善 | **沒有資料**。R012 只證明 adapter 能訓練、能載入、會改變輸出、工具呼叫能解析，不能說明它在市場中好或壞 | — |
| 4 | Persona 和 SFT 有沒有交互作用 | **沒有資料**，需要 B0–B3 四組的完整矩陣 | — |
| 5 | buyer 和 seller 的主要失敗行為 | buyer：**重複購買或超過需求**（3/3），而且**有錢卻沒買滿需求**；seller：幾乎沒有，只有 1/3 有浪費行動。見 FAILURE_ANALYSIS §2–3 | 規則自動判定，n=3 |
| 6 | 失敗來自哪個環節 | buyer 的 F4 最可能是**狀態理解或推理**：每一回合的觀察裡都直接顯示了 `units_bought` 和 `utility_of_next_unit`，資訊是有的；不是 Tool Calling，因為 F1 = 0；資料品質目前無從判斷 | 推論，見 FAILURE_ANALYSIS §4 |
| 7 | 結果在不同市場、對手和重複實驗中是否穩定 | **無法評估穩定性**，但有證據顯示**變異很大，而且會隨對手組成改變**，見下方 §4 | 已量到的變異 |
| 8 | 哪些有證據、哪些待驗證 | 見 §4 和 FAILURE_ANALYSIS §5 | |
| 9 | 下一輪最值得研究的三個問題 | 見 §6 | |

## 4. 穩定性（問題 7）

**已量到的事實**
- **複本之間差異很大。**
  - seller B0：SD 是 $48，三個複本的範圍是 $193–288。
  - buyer B0：SD 是 $114，範圍是 −$147 到 +$80。
  - 複本之間唯一的差別是抽樣和座位，可見即使設定完全相同，結果也會差很多。
- **市場之間差異很大。**
  - R010 中，TA seller 在兩個市場的 se 介於 69 到 115 之間。
  - 例如 ta_seller_p3 是 −61 ± 115。
- **錨點會隨對手組成大幅移動。**
  - 同樣是 3 個 TA seller：在 R010 中面對 TA buyer 時，錨點是 −61 / 121；在 R011 中面對 B0 buyer 時，錨點變成 206 / 226。
  - R011 的 TA seller 賺到 $79–396，比 R010 高。
- **錨點的間距可能非常窄。**
  - buyer 的兩個錨點只差 $14.8（R011），甚至只差 $2.2（R010 的 TA buyer）。
  - 錨點分數 = 通過兩個錨點的直線，所以 0.10 分在 R011 buyer 只相當於約 **$2.1**，在 R010 seller 則相當於約 **$26**。
  - B0 buyer 的 grade 會到 −6 到 −12，主要就是因為間距太窄、尺度被放大，不代表能力真的差了這麼多倍。

**可能的解釋**（未驗證）
- R011 的 TA seller 賺比較多，很可能是因為 B0 buyer 重複購買，把現金轉移給了 seller。這和 FAILURE_ANALYSIS §2.2 的「浪費的現金」數字方向一致。
- 也就是說，**同場的對手會影響錨點**。計畫 §3.6 已經點出這種同場干擾，現在在 pilot 中實際看到了。

**還沒回答的問題**
- 換一個 economy、開啟 rotation、或重複多次之後，B0 的排名和失敗分布還成立嗎？這一輪每個 B0 只有 1 個 agent-market，無法回答。

## 5. 對下一輪設計有直接影響的量測結果

### 5.1 預算
- 剩餘預算：25 − 3.35 ≈ **21.7 GPU-h**。
- M4 的 Dev 矩陣：計畫是 25 個市場，以實測每個市場 44–52 分鐘計算，**約需 18–22 GPU-h**。
- M3 全量 SFT：以 1,600 tok/s 計算，seller 約 1.3 億 token 要約 23 小時，buyer 約 3 億 token 要約 52 小時。
- **照原計畫做，M3 + M4 會遠遠超過上限。** 必須縮小規模，這需要使用者決定。

### 5.2 樣本數 [估]
這是粗估，因為 SD 只有 n=3，誤差很大：
- seller：配對差的 SD ≈ √2 × 48 ≈ $67。要讓 95% CI 的半寬小於 $26（相當於 R010 尺度的 0.10 分），大約需要 **26 個 block，也就是約 2 個 economy**。
- buyer：SD 約 $114，而 0.10 分只相當於 $2–3。**用錨點分數根本無法偵測到效果**；若改以美元計，要偵測 $30 的差異大約需要 110 個 block，也就是約 7 個 economy。
- 計畫 §3.6 規定「需要超過 3 個 economy 就先回報」，**buyer 已經觸發這一條**。

### 5.3 判定規則的問題
- 預先登記的規則是「|Δ| ≥ 0.10 分」。在錨點間距只有 $2–15 的情況下，這條規則變得非常敏感，而且每次錨點不同，標準也不一樣。
- **這是判定規則本身的問題，不是任何 variant 的效果。** 要不要修改（例如改用和 TA 的美元差，或加上錨點間距的下限），需要使用者在看到 B1 結果**之前**決定，才符合預先登記的原則。

## 6. 下一輪最值得研究的三個問題（依證據強度排序）

1. **buyer 的狀態追蹤能不能靠 persona 修正？**（計畫 RQ1 的 buyer 部分）
   - 證據最強：B0 buyer 3/3 都有 F4；浪費的現金和 surplus 的排序完全相反；溢價 = 0；需要的資訊每一回合都直接顯示在觀察裡。
   - 如果 persona v1 明確要求「只買 `utility_of_next_unit` 裡還有的商品」，就能直接檢驗「瓶頸是知不知道該怎麼做，而不是能力」這個假說。不需要新實驗，B1 本來就在計畫中。
2. **在目前的成本和變異下，這個實驗設計到底偵測得到效果嗎？**
   - 證據：每個市場 44–52 分鐘、複本 SD 為 $48 和 $114、buyer 錨點間距只有 $2–15、預算剩 21.7 GPU-h。
   - 這是 M3、M4 能不能得出結論的前提，要先決定判定指標和 M4 的規模，再跑 B1–B3。
3. **官方資料的 SFT 對 buyer 的狀態追蹤是幫助還是傷害？LoRA 的覆蓋範圍夠不夠？**（計畫 RQ2 和 H2）
   - 證據：pipeline 已經可以走通，但市場效果完全未知。
   - 另外，adapter 沒有掛到 24 層 linear-attention 的投影層。
   - M3 必須抽樣。抽樣方式，以及要不要加掛 linear-attention 的 LoRA，都要在 M3 前決定。

**排序理由：**
- 第 1 題是唯一一個有直接行為證據、而且不需要額外成本的問題。
- 第 2 題決定第 1 題和第 3 題的結論能不能成立。
- 第 3 題目前只有「pipeline 可行」的證據，還沒有任何效果的證據。

## 7. 限制
- 每個 B0 複本 n=1；只有 1 個 economy；沒有 rotation。
- 失敗標籤全部由規則自動判定，人工標註 0 筆（F5、F7 還沒標）。
- 錨點只由 3 個 TA 決定。
- 結果檔不在本機，本報告的數字都以使用者貼上的輸出為準。
