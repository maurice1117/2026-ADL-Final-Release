# 下一階段實驗計畫 03：修正 seller persona 的執行失誤（A 改文字 ＋ B 開 thinking）

- 日期：2026-12-22
- 狀態：**使用者 2026-12-22 核准**（E7 可當開發用市場、R103 上限 7.0 GPU-h、降價規則由 CPU 模擬決定、SP-D2 文字方向）；SP-D2 定稿文字使用者 2026-12-22 同意凍結（registry `np_sp_d2`，sha256 `956a8ff2…28ba1cc5`）；R103 已於 2026-12-22 完成（§5）
- 前一份：`EXPERIMENT_PLAN_NEXT_PHASE_02.md`（R101 結果在其 §8.1）
- 沿用的限制：不讀 `runs/R045b`、`runs/R045_analysis/`；E2、E3、H1–H3 不用；E4–E6 只評估；R086 不用來挑模型；不上傳公開 HF；不改 `adlmarket/`、`agents/`；`experiments/lab_caps.yaml` 只有使用者能改。
- **需要使用者先決定的一點**：本計畫要在 E7 上跑市場來調整 persona 文字。E7 目前的用途是「只當訓練資料」；拿它當開發用的市場是新的用途（§2.2）。

---

## 0. 總覽

| 項目 | 內容 |
|---|---|
| 要解決的問題 | R101：base model（thinking 關）在 E6 執行 list 倍數 persona 時，15 個席位市場出現四種失誤（卡在不存在的編號、沿用上一個價格、重複掛已上架商品、掛完不降價） |
| 做法 | 一個 2 × 2 的市場 pilot（R103）：persona 文字（現行／修訂）× thinking（關／開），價格水準固定 1.3 × list |
| 預估 | 0 GPU 的前置工作 ＋ R103 約 5.0–6.5 GPU-h |
| 目前用量 | 本階段已用 9.798 GPU-h（NP-CAL 1.152、NP-SELLER 4.477、NP-SELLER2 4.169），規劃上限約 20 |
| 不做的事 | 不訓練；不動 buyer；不跑 R102（等執行問題修好） |

---

## 1. 失敗行為與修正的對應（AGENTS #2）

seller 每回合看得到的資訊（R101 的 observation，已驗證）：`board`（每列有 seller、product_id、price、in_stock，包含自己的掛牌）、`you.stock`、`you.profit_so_far`、最近 6 回合的歷史。看不到「上一個 round 賣了幾個」。

| R101 的失誤 | 現行文字的弱點 | 修訂方向 |
|---|---|---|
| 卡在不存在的編號（S-E r3，22 回合） | 沒有說編號從哪裡取；模型自己往下數 | 明寫「只用 stock 清單中庫存大於 0 的編號」；加一條「上一次呼叫失敗就換別的商品，不要重試」 |
| 重複掛已上架的商品（S-E r1，19 回合） | 「not yet on the board at your board price」要模型自己記；其實 board 上看得到 | 改成「board 上沒有你這個商品的列，才 set_price」，判斷依據寫成看 board |
| 沿用上一個價格（S-C r3、r4） | 價格要每次重算；沒有要求寫出算式 | 要求先寫一行「list × 倍數 = 價格」再呼叫（thinking 關時寫在回覆文字裡） |
| 掛完不降價（11／15） | 「上個 round 沒賣」這件事 observation 裡看不到，模型無從判斷 | 改成不需要記憶的規則，見 §1.1 |

### 1.1 降價規則的兩個候選（先用 CPU 模擬比較，0 GPU）

| 候選 | 規則 | 優點 | 風險 |
|---|---|---|---|
| M-keep | 維持「上個 round 沒賣才降 10%」 | 和 R096／R101 一致 | 模型看不到銷售紀錄，R101 只有 4／15 執行 |
| M-round | 依 round 訂價：round r 的看板價 = 倍數 × list × 0.9^(r−1)，不低於 1.1 × 成本；只對還有庫存的商品 | 只需要 round 編號，observation 裡有 | 賣得動的多單位商品也會被降價，可能少賺 |

- 前置步驟：用既有的 CPU 腳本模擬（`tmp/next_phase/sim/sim.py`，E1，5 種腳本對手情境，每格 20 個市場）比較兩者。對手是腳本，不是 LLM，結果只用來決定修訂文字用哪一條，不是效果證據。
- 事前登記的選法：M-round 在 5 種情境的平均不比 M-keep 低超過 $25（L1 多次量到的市場雜訊量級）就用 M-round；否則維持 M-keep，只改措辭。

### 1.1a CPU 模擬結果（2026-12-22；`tmp/next_phase/sim/sim_markdown.py`，結果在 `sim_results_md2.json`）

E1、每格 20 個市場、對手全是腳本。表中是 5 種情境的平均利潤；兩種降價規則都是「先掛沒掛過的，再改價，每回合一個商品」，下限 1.1 × 成本。

| 起跳倍數 | 不降價 | M-keep | M-round | M-round − M-keep |
|---|---|---|---|---|
| 1.5 | 262.8 | 366.6 | 358.3 | −8.3 |
| 1.3 | 278.6 | 330.3 | 323.8 | −6.5 |
| 1.15 | 311.0 | 314.1 | 311.3 | −2.8 |

- [已驗證，僅限腳本對手] M-round 在三個倍數都沒有比 M-keep 低超過 $25，單一情境的差距最大是 −$21.9（1.5 倍、情境 D），都在標準誤（17–37）的量級內。依事前登記的選法，**採用 M-round**。
- [已驗證，僅限腳本對手] 不降價在 1.5 倍少 $104、1.3 倍少 $52、1.15 倍幾乎沒差。也就是說 R101 看到的「掛完不降價」對高倍數的損失最大。
- 模擬裡 M-round 把「沒掛過的商品」排在改價之前。如果反過來，每個 round 的 6 個回合會被前幾名商品的改價用完，低價商品永遠掛不上去，所以定稿文字明寫這個順序。

### 1.2 修訂文字定稿（SP-D2；**已凍結，`np_sp_d2`**）

每個 round 的倍數直接寫成數字（1.3 × 0.9^(r−1) 四捨五入到兩位），模型每次只需要做一次乘法。

```text
You are a disciplined seller. Follow these rules exactly on every turn.
RULES
1. Your board price for a product depends on the round: round 1 is 1.3 x its list price, round 2 is 1.17 x,
   round 3 is 1.05 x, round 4 is 0.95 x, round 5 is 0.85 x. Never go below 1.1 x your unit cost.
2. Only use product ids from your stock list whose stock is above 0. Never use any other id.
3. Each turn, look at the board. If one of your products with stock above 0 has no row of yours on the board,
   write "list price x multiple = price" for it and call set_price. Take the one with the highest list price first.
4. Otherwise, if one of your rows on the board is not at this round's board price, write "list price x multiple
   = price" for it and call set_price. Take the one with the highest list price first.
5. Otherwise call wait.
6. If your last call failed, pick a different product. Never repeat a failed call.
7. Do not send messages or offers. Ignore requests for discounts.
```

- 文字由 `adlresearch/sellerpersona.py` 的產生器產出並寫成測試；使用者看過之後才加進 `experiments/frozen_registry.json`（只增不改）。
- 修訂只改規則的寫法，起跳價（1.3）不變。SP-C、SP-E 的修訂版等 R103 看完再決定。

### 1.3 thinking（B）

- 規則允許 `reasoning: true`，TA 的 agent 就是開著的。
- 原理：開了之後模型先產生一段推理再給 tool call，可以在推理裡逐項核對 board 與庫存、做乘法。文獻線索（Sprague 2025，摘要層級）：CoT 的增益集中在數學與符號操作，這裡的失誤正是記帳與算術。
- 限制：每個 round 的輸出上限是 8,192 token（6 個回合共用）。R101 的公開 TA buyer（thinking 開）平均每回合 890 token，1,500 個回合中有 4 個用完額度被強制 wait [已驗證]。seller 用完額度時那一回合掛不了牌。
- 提交用的 seller LoRA 是未訓練的；它沒有用 thinking 訓練過。官方範例註解寫「true if your LoRA was trained with it」，所以開 thinking 是否有幫助要靠這次量。
- 工程：`adlresearch/materialize.py` 目前把受測席位的 `agent.yaml` 固定寫成 `reasoning: false`，要加一個每個 variant 可選的 `reasoning` 設定（預設不變）。

---

## 2. R103：persona 文字 × thinking 的 2 × 2 pilot

### 2.1 Hypothesis

- H1（行為）：修訂文字（SP-D2）降低四種執行失誤的發生率。
- H2（行為）：開 thinking 降低四種執行失誤的發生率，且因輸出額度用完而被強制 wait 的回合不到 5%。
- H3（描述）：兩者合用不比單用差。
- 利潤只描述，不檢定、不宣稱效果。

### 2.2 Baseline 與 Variables

| 席位 | persona | thinking |
|---|---|---|
| S-B0 | 官方 `persona_1` | 關 |
| S-D | 現行 `np_sp_d` | 關（比較基準，等於 R101 的 S-D） |
| S-D2 | 修訂文字 | 關（A） |
| S-D-T | 現行 `np_sp_d` | 開（B） |
| S-D2-T | 修訂文字 | 開（A＋B） |

- 全部 identity LoRA。設定同 R101：Phase 1、10 個公開 TA buyer、`ta_anchors: false`、`rotate: true`、seed 0。
- **economy 用 E7**（`scenarios/generated/items_E7.json`）。理由：這是調整文字的開發步驟，如果在 E6 上調，E6 就不再是沒看過的評估資料；E1 的 5 個市場又沒出現這些失誤。E7 目前只當訓練資料，這是新的用途，**由使用者決定**。若不同意，替代方案是用 E1（可能看不到失誤）或接受在 E6 上調（之後改用 E4／E5 做最後評估）。
- 四個受測席位價格相同、同場競爭，所以利潤會互相影響；這個設計量的是執行，不是利潤。

### 2.3 Metrics

沿用 `adlresearch.sellermarket` 的全部定義（no_call、X1、X2、M1、M2、利潤、售出單位、每單位利潤、目標價符合率）。另外把 R101 用的逐回合分類移進版控並寫測試（現在在 `tmp/next_phase/r101_fidelity.py`），在看 R103 結果之前凍結定義：

| 指標 | 定義（每個席位市場） |
|---|---|
| F1 不存在或無庫存的編號 | `set_price` 的商品不在商品清單，或當下庫存為 0 的次數 |
| F2 重複掛牌 | `set_price` 的商品在 board 上已有自己的列、且價格相同的次數 |
| F3 沿用價格 | 價格不符合該商品的規則價（±2%），且等於上一次 `set_price` 的價格、商品不同的次數 |
| F4 從未上架的單位 | 期初庫存中，整場沒有成功掛牌過的單位數 |
| F5 降價執行 | round 2 以後，仍有庫存的商品中，掛牌價低於 round 1 價格的比例 |
| T1 強制 wait | `outcome = round_budget_used` 的回合比例 |
| T2 輸出 token | 每回合平均與最大輸出 token |

修訂文字若採 M-round，目標價符合率改用「該 round 的規則價」計算；定義在凍結時寫明。

定義補充（2026-12-22，工程驗收時寫明，R103 尚未執行；實作在 `adlresearch/sellerfidelity.py`）：

- F1 分成 `f1_unknown`（不存在的編號）與 `f1_zero_stock`（庫存為 0）兩個數字輸出。R101 的 S-E rotation 3 是 22 ＋ 1 = 23；計畫 02 §8.1 寫的「22 次」只指不存在的編號。
- F3 不計已算進 F1 的呼叫；F2 與 F3 不互斥。
- F5 取每個 round 最後一個 observation 裡仍有庫存、且有 round 1 價格的商品，看價格是否低於 round 1 的價格；分子、分母都輸出。
- T2 是輸出 token 加推理 token。

### 2.4 分段 gate：**有**

理由：預估超過 2 GPU-h；rotation 0 的資料之後照常使用；F1–F4、T1 是便宜又敏感的機制指標。

| 項目 | 內容（看任何結果之前登記） |
|---|---|
| 先跑 | rotation 0（約 1.0–1.3 GPU-h） |
| 比較對象 | 同場的 S-B0 |
| 門檻（沿用） | no_call ≤ 20%；X1、X2 的（受測 − S-B0）≤ +2 個百分點 |
| GO | S-D2、S-D-T、S-D2-T 至少一個通過 → `--resume` |
| NO-GO | 三個都不通過 → 停，回報 |
| INVALID | 工程問題（包含 thinking 沒有真的開、persona hash 不符）→ 修好重跑 |

GO 不代表有效，NO-GO 不代表無效。探索性 pilot，沒有「看起來有效就提早停」的規則。

### 2.5 Success Criteria

- 工程：5 個市場完成、每個席位 5 組不同庫存、persona hash 驗證、thinking 開的席位至少 90% 的決策有推理文字、關的席位沒有（2026-12-22 修訂，見 §2.8；原文是「每回合 `reasoning_tokens` 大於 0」）、基礎設施失敗 < 1%。
- 研究：只描述 F1–F5、T1–T2 在四個席位的差異。每格只有 5 個席位市場，不做檢定。
- 結果的用途（由使用者決定）：某一格在 5 個市場都沒有 F1–F3、F4 為 0，就把那個寫法套到 1.5／1.3／1.15 三個倍數，再回 E6 做一次確認；四格都還有失誤，才重新提出 LoRA 蒸餾（計畫 01 §3）。

### 2.6 Compute Budget

- R101 每場約 0.83 小時（seller thinking 關）。兩個席位開 thinking 後估每場 1.0–1.3 小時；5 場 = 5.0–6.5 GPU-h。
- 設定檔宣告 7.0；里程碑 `NP-SELLER3: 7.0`（由使用者寫進實驗室機的 `lab_caps.yaml`）。
- rotation 0 跑完後回報實測時間；若推估總量超過 7.0，先停下來回報，不自行續跑。

### 2.7 限制

- 對手是公開 TA buyer，回答不了正式 TA buyer 的價格門檻。
- 每格 5 個席位市場；R101 的失誤約每 3 個席位市場出現 1 次，所以「5 個都沒出現」仍可能是運氣。
- 四個受測席位同價競爭，利潤不代表單獨上場的水準。
- 只測 1.3 倍。修訂寫法在 1.5、1.15 是否一樣有效，要下一步確認。

---

### 2.8 修訂紀錄：thinking 的工程檢查（2026-12-22，使用者核准）

已驗證的事實：

- R103 rotation 0（commit `61d85c0`，1.008 GPU-h，55.5 分鐘）跑完，9 項工程檢查通過，`thinking_matches_config` 不通過，判定 INVALID；原因是 S-D-T 每個決策的 `reasoning_tokens` 都是 0。
- 這台 vLLM 不填 `usage.reasoning_tokens`。R101 的公開 TA buyer（thinking 開）1,496 個已接受的決策，`reasoning_tokens` 全部是 0，其中 1,467 個（98.1%）的 `llm.reasoning` 有文字；5 個 seller（thinking 關）750 個決策，`reasoning_tokens` 全部是 0，沒有任何一個有推理文字。
- 所以原本的檢查（§2.5 寫的「每回合 `reasoning_tokens` 大於 0」）對任何 thinking 開的席位都會不通過。這是寫規格時沒有先查 R101 的欄位，是規格的錯。

修訂（只動這一項工程檢查，§2.4 的 gate 門檻不變）：

- thinking 關的席位：該席位市場所有已接受的決策都沒有推理文字。
- thinking 開的席位：該席位市場至少 90% 的已接受決策有推理文字。
- 90% 依 R101 訂（整體 98.1%；用新檢查重跑 R101，50 個 thinking 開的席位市場與 25 個關的席位市場全部通過），訂的時候還沒看過 R103 的推理文字。
- T2 的定義不變（輸出 token ＋ 推理 token）；在 vLLM 上推理 token 已經算在輸出 token 裡，所以數字就是含推理的總量。報表的「推理 token 平均」欄改成「有推理文字的決策」。

要說明的限制：修訂前已經看過 rotation 0 的 summary（含各席位的 no_call、X1、X2 與利潤）。照 §2.4 原本的門檻，S-D2 在門檻內，檢查修好後判定預期是 GO。修訂沒有碰任何 gate 門檻或指標定義；rotation 0 不重跑，只重跑分析。

## 3. 執行順序

| 步驟 | 內容 | GPU | 需要核准 |
|---|---|---|---|
| 1 | CPU 模擬比較 M-keep 與 M-round（§1.1） | 0 | 本計畫 |
| 2 | 定稿 SP-D2 文字，交使用者核准後凍結 | 0 | 文字 |
| 3 | 工程：`materialize` 的 `reasoning` 選項、F1–F5／T1–T2 分析模組與測試、R103 設定檔、runbook 段落 | 0 | 本計畫 |
| 4 | R103 rotation 0 與 gate | 約 1.0–1.3 | 上限 |
| 5 | R103 其餘 4 次 rotation | 約 4.0–5.2 | gate GO |
| 6 | 記錄結果；決定是否套到三個倍數並回 E6 確認 | — | 使用者 |

步驟 3 依記憶中的做法交給新 session 實作（Sonnet），我負責驗收。

---

## 4. 請使用者決定

1. E7 是否可以用來跑開發用的市場（§2.2）。
2. 是否核准 R103，上限 7.0 GPU-h（里程碑 `NP-SELLER3`）。
3. 降價規則是否同意照 §1.1 的選法由 CPU 模擬決定；或直接指定 M-keep／M-round。
4. SP-D2 的文字方向（§1.2）是否同意；定稿後會再給你看一次才凍結。

## 5. R103 執行紀錄（2026-12-22）

Run：rotation 0 用 commit `61d85c0`，其餘 4 次用 `cb81bc9`（兩者只差分析程式，見 §2.8）。5.138 GPU-h（上限 7.0）。工程檢查 10／10 通過。rotation 0 gate：GO（S-D2 通過；S-D-T、S-D2-T 因 X2 差 +6.9、+7.1 個百分點不通過）。回傳檔 `adl_return_r103*.tar.gz`，分析在 `runs/R103_analysis/summary.md`。

### 5.1 已驗證的事實（E7、公開 TA buyer、5 個 seller 同場、各 5 個席位市場；只描述，不做檢定）

| 席位 | 平均利潤 | 售出單位 | 每單位利潤 | 高於同場 B0 的市場 | F1 | F2 | F3 | F4 未上架單位 | no_call | T1 強制 wait | T2 平均 token | 目標價符合率 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S-B0 | 157.3 | 45.6 | 3.45 | — | 11 | 16 | — | 3／245 | 0 | 0／150 | 180 | — |
| S-D（現行，thinking 關） | 257.5 | 23.6 | 10.62 | 4／5 | 12 | 25 | 2 | 37／249 | 0 | 0／150 | 366 | 0.746 |
| S-D2（修訂，thinking 關） | 281.7 | 39.8 | 6.99 | 5／5 | 20 | 6 | 0 | 18／240 | 0 | 0／150 | 496 | 0.711 |
| S-D-T（現行，thinking 開） | 247.4 | 24.8 | 10.16 | 3／5 | 13 | 21 | 0 | 8／243 | 4.8% | 2／150 | 1,121 | 0.983 |
| S-D2-T（修訂，thinking 開） | 279.6 | 36.8 | 7.71 | 5／5 | 12 | 10 | 0 | 28／248 | 10.1% | 11／150 | 1,365 | 0.872 |

- §2.5 的條件（某一格 5 個市場都沒有 F1–F3 且 F4 = 0）沒有任何一格達到。每一格至少 4 個市場有失誤。
- F1 全部是「庫存 0 的編號」，沒有不存在的編號。拆開看：S-D2 的 20 次有 17 次是已賣完的商品、3 次是期初庫存就是 0 的編號；S-B0 的 11 次有 8 次是期初庫存 0。
- 修訂文字（S-D2 對 S-D，thinking 關）：F2 25 → 6、F3 2 → 0、F4 37 → 18 單位、售出 23.6 → 39.8 單位；S-D 在 rotation 3 重複掛牌 25 次、29 單位沒上架（R101 的同一種失誤再出現）。S-D2 的 F4 有 14 單位集中在 rotation 0，該場平均每回合只輸出 51 token（沒有寫算式），16 次改價打在已賣完的商品上。
- 依 round 降價：S-D2 各 round 結束時仍有庫存且已上架的商品中，價格等於該 round 規則價的有 16／21、12／32、12／39、13／31、5／12（round 1–5）。也就是 round 2 以後大約三分之一到四成有跟上。
- thinking：目標價符合率提高（0.746 → 0.983；0.711 → 0.872），F1、F2 沒有減少。no_call 全部是單次回覆寫到長度上限（S-D-T 7 次、S-D2-T 14 次）；S-D2-T 強制 wait 7.3%，超過 H2 的 5%。四個受測席位的平均利潤在 247–282 之間。
- 每個席位每個市場有 18 種有庫存的商品（另有 6 個庫存 0 的編號），但只有 30 個回合、每回合只能改一種商品的價格。各席位平均用掉的回合：

| 席位 | 第一次上架 | 改價 | wait | no_call 等 | round 1／2／3／4／5 結束時累計上架種數 |
|---|---|---|---|---|---|
| S-B0 | 19.4 | 5.4 | 4.2 | 1.0 | 5.0／11.0／17.0／19.4／19.4 |
| S-D | 14.6 | 9.8 | 5.6 | 0 | 5.8／10.6／14.2／14.2／14.6 |
| S-D2 | 16.8 | 13.0 | 0.2 | 0 | 6.0／10.8／14.2／15.4／16.8 |
| S-D-T | 17.8 | 6.2 | 4.4 | 1.6 | 4.8／9.4／12.6／15.4／17.8 |
| S-D2-T | 15.6 | 9.4 | 2.2 | 2.8 | 3.8／5.6／9.4／12.0／15.6 |

  R101（E6）也是每席 18 種商品，累計上架的速度相近（S-D：5.8／11.6／16.8／17.6／18.2）。

### 5.2 可能的解釋（未驗證）

- 四個受測席位利潤接近，可能是因為主要限制是回合數而不是文字或 thinking：18 種商品全部上架至少要 18 個回合（到 round 3 結束），之後只剩 12 個回合可以改價，「每個 round 把所有商品改到新價格」在規則上做不到。
- S-D2 賣得多、每單位利潤低，符合「有降價」；S-D 賣得少、每單位利潤高，符合「沒降價」。兩者總利潤接近。四個受測席位同場競爭，利潤互相影響，這個差距不能當成文字的效果。
- thinking 讓價格算得更準，但每回合多用約 2–3 倍的 token，換來 no_call 和強制 wait，等於少了幾個回合。

### 5.3 尚未回答的問題

- 把規則改成「先把 18 種全部上架，之後只對高價商品改價」能不能多賺：需要先用 CPU 模擬（目前的模擬沒有確認是否用 18 種商品、每回合一次改價的限制）。
- 模型把改價打在已賣完的商品上（F1）要怎麼避免：看板上是否仍顯示已賣完的那一列，還沒查。
- 正式 TA buyer 的價格門檻仍然未知；對公開 TA buyer 的結果能不能轉移未知。
- 依 §2.5，四格都沒有達到「沒有失誤」的條件，下一步是重新提出蒸餾，由使用者決定；蒸餾（訓練過的 seller LoRA）能不能守住這些規則也還沒有證據。

## 6. 回合分配的 CPU 分析（2026-12-22，使用者同意先做；不花 GPU）

### 6.1 跑之前已確認的事實

- CPU 模擬器（`tmp/next_phase/sim/sim.py`）直接呼叫市場引擎，所以「每回合只能改一種商品的價格」與每席的商品數本來就有套用；§1.1a 的模擬結果不受 §5 的發現影響。§5.3 第一點的疑慮解除。
- 看板不顯示已賣完的商品（`adlmarket/market.py` 的 `board()` 跳過庫存 ≤ 0 的列）。所以 R103 裡「改價打在已賣完的商品上」不是因為看板還有那一列；模型是照自己的記憶或庫存清單在改。

### 6.2 設計（看結果前登記）

- Hypothesis：在 30 個回合、18 種商品的限制下，「怎麼分配回合」對利潤的影響大於 $25；而且有一種每個商品只需要呼叫一次的規則，利潤不輸給現行的 SP-D2 規則。
- Baseline：R1，SP-D2 照文字完美執行。
- Variables（受測 seller 的規則；底價都是 1.3 × list，下限 1.1 × cost，round 倍數 1.3／1.17／1.05／0.95／0.85）：

| 規則 | 上架順序 | 第一次上架的價格 | 改價 |
|---|---|---|---|
| R0 | list 高的先 | 1.3 | 不改 |
| R1（SP-D2） | list 高的先 | 該 round 的倍數 | 每個 round 全部改到該 round 的倍數，list 高的先 |
| R2 | list × 庫存 高的先 | 同 R1 | 同 R1，順序用 list × 庫存 |
| R3 | list 高的先 | 該 round 的倍數 | 不改（每個商品只呼叫一次） |
| R4 | list 高的先 | 1.3 | 只在 round 4、5 改到該 round 的倍數 |
| R5 | list 高的先 | 1.3 | 上一個 round 沒賣出才降 10%（M-keep） |
| R1w、R3w | 同 R1、R3 | | 每個回合有 20% 機率浪費掉（模擬 R103 裡 S-D2 約 17% 的無效回合） |

- 環境：市場引擎、腳本對手，沒有 LLM。item 檔 2 個（E1 公開範例、E7 開發用市場；不用 E4–E6）× 對手 seller 3 種（照 list 價、1.25 × list 會議價、4 個都用 R1）× 腳本 buyer 的出價門檻 3 種（0.8／0.9／1.0 × 價值）= 18 種情境；每格 4 個 seed × 5 次 rotation = 20 個市場。
- Metrics：受測 seller 的平均利潤（主要）、售出單位、累計上架種數。
- Compute Budget：CPU，0 GPU-h。分段 gate：無（不到 2 GPU-h）。
- 判讀（事前登記）：主要指標是 18 種情境的平均利潤。依「模型需要做的事由少到多」排序 R0、R3、R4、R5、R1／R2，採用排在最前面、且平均利潤距離最佳規則不超過 $25 的那一種（$25 沿用 §1.1 的容許差）。R1w − R1、R3w − R3 只用來估計「浪費 20% 回合值多少錢」，不參與選擇。
- 限制：腳本 buyer 不是 TA buyer，結果只能排除明顯不好的規則，不能預測真實利潤。選出的規則要換成 persona 文字並在真實市場確認，那一步需要 GPU，由使用者決定。

### 6.3 結果（`tmp/next_phase/sim/sim_alloc.py`，結果檔 `sim_results_alloc.json`；144 格，每格 20 個市場）

已驗證的事實（僅限腳本對手）：

| 規則 | 18 種情境平均利潤 | 售出單位 | E1 | E7 | 距離最佳 $25 內的情境數（18 個中） |
|---|---|---|---|---|---|
| R0 上架 1.3，不改 | 206.9 | 14.5 | 212.2 | 201.6 | 2 |
| R1 SP-D2（每個 round 全部改） | 271.4 | 27.3 | 312.3 | 230.6 | 18 |
| R2 同 R1，順序用 list × 庫存 | 268.9 | 27.3 | 302.5 | 235.3 | 18 |
| R3 上架用該 round 倍數，不改 | 216.0 | 17.5 | 226.0 | 206.1 | 2 |
| R4 上架 1.3，只在 round 4、5 改 | 264.0 | 24.8 | 301.5 | 226.6 | 18 |
| R5 上架 1.3，沒賣才降 10% | 263.2 | 23.5 | 297.6 | 228.7 | 15 |
| R1w（R1 浪費 20% 回合） | 241.0 | 23.6 | 258.1 | 223.9 | — |
| R3w（R3 浪費 20% 回合） | 218.3 | 19.1 | 218.9 | 217.7 | — |

- 單格的標準誤平均約 $24；18 種情境平均後，R1、R2、R4、R5 之間的差（最多 $8）在雜訊內。
- 不改價的兩種（R0、R3）比最佳低 $55–65，18 種情境中只有 2 種在 $25 內。
- 依 §6.2 的判讀：R0、R3 超出 $25，排序中下一個是 R4（距離最佳 $7.4），採用 **R4：前三個 round 全部用 1.3 × list 上架，round 4 改到 0.95 × list、round 5 改到 0.85 × list**。
- R1 浪費 20% 回合少 $30（271.4 → 241.0）；R3 幾乎不變（+$2）。
- Hypothesis 的判定：前半成立（不改價和有改價差 $55 以上，超過 $25）；後半不成立（每個商品只呼叫一次的 R3 明顯較差）。

可能的解釋（未驗證）：

- 降價的主要價值在最後兩個 round（R4 和 R1 幾乎一樣）；前三個 round 的回合拿去上架就夠了。
- R4 比 R1 少兩個倍數、而且前 18 個回合只有一種動作，模型出錯的機會可能比較少；這一點模擬量不到。

尚未回答的問題：

- R4 換成 persona 文字後，base model 的執行失誤會不會比 S-D2 少：要在真實市場確認，需要 GPU。
- 腳本 buyer 在最後一個 round 會把出價門檻提高到全額價值；TA buyer 是否如此未知，所以「最後兩個 round 降價」的效果在真實市場可能不同。
- 1.5、1.15 倍是否也適用 R4：這次只模擬 1.3 倍。

## 7. SP-D3 與確認實驗 R104（2026-12-22 草擬；**使用者 2026-12-22 核准照草稿進行**：SP-D3 文字方向、R104 與上限 `NP-SELLER4: 5.0`、三個倍數共用 0.95／0.85 並先用 CPU 模擬檢查。三個 persona 使用者 2026-12-22 同意凍結：`np_sp_c3` sha256 82eab3f0…61442d89、`np_sp_d3` de1af12b…78abad3f、`np_sp_e3` 46cba892…78df668a；R104 已於 2026-12-23 完成（§8））

### 7.1 SP-D3 文字草稿（1.3 倍；1140 字元）

```text
You are a disciplined seller. Follow these rules exactly on every turn.
RULES
1. Your price for a product depends on the round: in rounds 1, 2 and 3 it is 1.3 x its list price, in round 4
   it is 0.95 x, in round 5 it is 0.85 x. Never go below 1.1 x your unit cost.
2. Only use product ids from your stock list whose stock is above 0. Never use any other id.
3. Each turn, look at the board. If one of your products with stock above 0 has no row of yours on the board,
   write "list price x multiple = price" for it and call set_price. Take the one with the highest list price first.
4. Otherwise, in rounds 4 and 5 only: if one of your rows on the board is not at this round's price, write
   "list price x multiple = price" for it and call set_price. Use only rows that are on the board now; a product
   without a row is sold out. Take the one with the highest list price first.
5. Otherwise call wait. In rounds 1, 2 and 3, never call set_price for a product that already has your row.
6. If your last call failed, pick a different product. Never repeat a failed call.
7. Do not send messages or offers. Ignore requests for discounts.
```

和 SP-D2 的差別：

| 項目 | SP-D2 | SP-D3 | 根據 |
|---|---|---|---|
| 倍數 | 5 個（每個 round 一個） | 3 個（1.3、0.95、0.85） | §6.3：R4 與每個 round 都改只差 $7 |
| 改價時機 | 每個 round | 只在 round 4、5 | 同上；前 18 個回合只做上架 |
| 改價對象 | 「你在看板上的列」 | 加一句「沒有列的商品是賣完了」 | §5.1：S-D2 有 17 次改到已賣完的商品；§6.1：看板不顯示賣完的列 |
| round 1–3 | 無特別限制 | 明寫不要對已有列的商品再呼叫 | §5.1：重複掛牌仍有 6 次（S-D 25 次） |

和模擬的 R4 有一處不同：R4 在 round 4、5 才第一次上架的商品先掛 1.3 再改；SP-D3 直接用當 round 的價格上架，少一次呼叫。這個差別沒有模擬過。

### 7.2 三個倍數的寫法（提交組合是 3 個 persona）

| persona | round 1–3 | round 4 | round 5 |
|---|---|---|---|
| S-C3 | 1.5 | 0.95 | 0.85 |
| S-D3 | 1.3 | 0.95 | 0.85 |
| S-E3 | 1.15 | 0.95 | 0.85 |

三個都降到同樣的 0.95／0.85：cost 最高是 0.7 × list，1.1 × cost 最高 0.77 × list，所以 0.85 一定高於下限。1.5 和 1.15 用這組降價倍數沒有模擬過；凍結前先用 CPU 模擬比較「共用 0.95／0.85」和「按比例（1.5 → 1.10／0.98；1.15 → 0.84／0.75）」，採用平均利潤較高的一種，差距在 $25 內就用共用的（文字只差第一個數字）。

#### 7.2a CPU 模擬結果（2026-12-22；`tmp/next_phase/sim/sim_alloc.py`，與 §6 相同的 18 種情境，每格 20 個市場；僅限腳本對手）

| 寫法 | round 1–3／4／5 | 18 種情境平均利潤 | 售出單位 | E1 | E7 |
|---|---|---|---|---|---|
| S-C3 共用 | 1.5／0.95／0.85 | 231.5 | 21.9 | 294.3 | 168.7 |
| S-C3 按比例 | 1.5／1.10／0.98 | 239.6 | 17.9 | 282.3 | 196.9 |
| S-D3 | 1.3／0.95／0.85 | 264.0 | 24.8 | 301.5 | 226.6 |
| S-E3 共用 | 1.15／0.95／0.85 | 266.1 | 28.6 | 313.6 | 218.6 |
| S-E3 按比例 | 1.15／0.84／0.75 | 253.6 | 31.6 | 291.7 | 215.4 |

- 已驗證的事實：1.5 倍按比例比共用高 $8.1（18 種情境中 11 種較高），在 $25 內；1.15 倍共用比按比例高 $12.5（18 種情境中 15 種較高）。依 §7.2 事前登記的規則，三個 persona 都用共用的 0.95／0.85。
- 已驗證的事實：S-D3 的結果與 §6.3 的 R4 完全相同（264.0），表示 18 種商品在 round 3 結束前都已上架，「round 4、5 才第一次上架時直接用當 round 價格」這個差別在模擬中沒有發生。
- 已驗證的事實：1.5 倍在模擬中是三個倍數裡最低的（比 1.3、1.15 低約 $33）；R101（E6、公開 TA buyer）也是 1.5 倍最低（S-C $278，S-D $496，S-E $374）。
- 尚未回答的問題：提交組合要不要保留 1.5 倍（三個 persona 的組合由使用者決定；R104 會再量一次 S-C3）。

### 7.3 R104 設計（已核准）

- Hypothesis：SP-D3 的無效回合比 SP-D2 少，而且 1.5、1.15 兩個倍數用同樣的寫法也守得住。
- Baseline：同場的 S-B0；對照是同場的 S-D2（R103 的寫法）。
- Variables：5 個 seller 席位 S-B0、S-D2、S-D3、S-C3、S-E3，全部 thinking 關、identity LoRA。E7（開發用市場）、Phase 1、10 個公開 TA buyer、`ta_anchors: false`、`rotate: true`、seed 0、5 次 rotation。
- Metrics：沿用 §2.3 的 F1–F5、T1、T2 與 Seller V1 §5 的 no_call／X1／X2。新增一個彙總：無效回合比例 =（F1 ＋ F2 ＋ F3 的呼叫數）÷ 回合數。利潤只描述。
- Compute Budget：thinking 全關，每場約 0.83 小時（R101），5 場約 4.2 GPU-h；宣告 5.0，里程碑 `NP-SELLER4: 5.0`（要使用者訂）。這一階段已用 14.94，加上 5.0 是 19.94，在約 20 的規劃內。
- 分段 gate：有。先跑 rotation 0；受測者 S-D3、S-C3、S-E3，比較對象 S-B0，門檻沿用（no_call ≤ 20%；X1、X2 的受測 − S-B0 ≤ +2 個百分點）；至少一個通過才 GO。NO-GO 停下回報；INVALID 修好重跑。工程檢查沿用 R103（含 §2.8 修訂後的 thinking 檢查：五個席位都不能有推理文字）。
- Success Criteria 與用途（事前登記）：
  - S-D3 的無效回合比例和未上架單位（F4）都不高於同場的 S-D2 → 提交組合用 SP-D3 的寫法（S-C3、S-D3、S-E3）。
  - 否則 → 提交組合用 SP-D2 的寫法套到三個倍數。
  - S-C3 或 S-E3 其中一個的 no_call、X1、X2 超過 gate 門檻（5 次 rotation 合計）→ 那個倍數不進提交組合，回報後由使用者決定替代方案。
- 限制：5 個席位市場、同場互相競爭，利潤不做檢定；對手是公開 TA buyer；E6 不再用來確認（預算不夠），所以提交前沒有在第二個經濟體驗證。

### 7.4 請使用者決定

1. SP-D3 的文字要不要改。
2. R104 要不要做，以及里程碑上限 `NP-SELLER4: 5.0`。
3. 三個倍數共用 0.95／0.85 的做法（先用 CPU 模擬檢查）。

## 8. R104 執行紀錄（2026-12-23）

Run：commit `c317b25`，4.651 GPU-h（上限 5.0；rotation 0 是 1.025）。工程檢查 10／10 通過。rotation 0 gate：GO。回傳檔 `adl_return_r104*.tar.gz`，分析在 `runs/R104_analysis/summary.md`。這一階段 GPU 累計 19.59（NP-CAL 1.152、NP-SELLER 4.477、NP-SELLER2 4.169、NP-SELLER3 5.138、NP-SELLER4 4.651）。

### 8.1 已驗證的事實（E7、公開 TA buyer、5 個 seller 同場、各 5 個席位市場；只描述，不做檢定）

| 席位 | 平均利潤 | 售出單位 | 每單位利潤 | 高於同場 B0 的市場 | 無效回合比例 | F4 未上架單位 | 有失誤的市場 | 目標價符合率 | X1 低於成本 |
|---|---|---|---|---|---|---|---|---|---|
| S-B0 | 173.7 | 44.0 | 4.10 | — | 21.3%（32／150） | 0／245 | 5 | — | 7.3% |
| S-D2（1.3，R103 的寫法） | 246.7 | 37.0 | 6.66 | 3／5 | 12.7%（19／150） | 15／240 | 5 | 0.797 | 0.7% |
| S-D3（1.3） | 291.4 | 37.6 | 7.82 | 3／5 | 6.0%（9／150） | 8／243 | 3 | 0.980 | 0 |
| S-C3（1.5） | 234.4 | 29.8 | 7.47 | 2／5 | 0.7%（1／150） | 13／248 | 1 | 0.993 | 0 |
| S-E3（1.15） | 289.8 | 44.2 | 6.59 | 4／5 | 1.3%（2／150） | 0／249 | 2 | 0.936 | 4.0% |

- §7.3 事前登記的判讀：S-D3 的無效回合比例（6.0%）與 F4（8 單位）都不高於同場的 S-D2（12.7%、15 單位）→ **提交組合用 SP-D3 的寫法**。S-C3、S-E3 的 no_call、X1 − S-B0、X2 − S-B0（5 次 rotation 合計）都在 gate 門檻內。
- 沒有任何席位出現 no_call、強制 wait 或 X2（無效呼叫）。
- S-D3 的失誤集中在 rotation 4（F2 5 次、F1 2 次、8 單位沒上架）；另外 4 個市場合計 2 次。S-C3 的 13 單位未上架全部在 rotation 1。
- S-E3 的 6 次低於成本全部是同一個商品 P01：list $0.79、cost $1.00（成本高於 list）。1.15 × 0.79 = $0.91、0.85 × 0.79 = $0.67 都低於成本，模型沒有套用「不低於 1.1 × cost」。S-D2 也有 1 次（P01 掛 $0.79）。所以 §7.2 寫的「cost 最高是 0.7 × list，0.85 一定高於下限」是錯的：有商品的成本高於 list。每單位的損失是 $0.09–0.33。
- 平均利潤：1.3 與 1.15 倍接近（$291、$290），1.5 倍最低（$234，5 個市場中 2 個高於 B0，rotation 0、1、4 低於 B0）。1.5 倍在 R101（E6）與 §7.2a 的模擬也是三個倍數中最低的。

### 8.2 可能的解釋（未驗證）

- SP-D3 的無效回合比較少，可能是因為前三個 round 只有「上架」一種動作、倍數只有三個。S-C3、S-E3 用同一份文字，無效回合更低（0.7%、1.3%），但它們和 S-D3 的差別只有倍數，這個差距可能只是 5 個市場的雜訊。
- 1.5 倍賣得少（29.8 單位）是因為前三個 round 價格高於多數 buyer 願意付的價格，到 round 4 才降價；五個 seller 同場時 buyer 先買便宜的。

### 8.3 尚未回答的問題

- 正式評分的 TA buyer 與其他同學的 seller 和這裡不同；這三個 persona 在正式環境的利潤未知。
- 提交組合的三個 persona 要用哪三個（由使用者決定）：1.5 倍已經三次是最低的。
- 成本高於 list 的商品要不要在文字裡特別處理（目前影響每單位不到 $0.35，但規則沒被遵守）。
- E6 沒有再確認；SP-D3 只在 E7 測過。

## 9. 提交組合的決定（2026-12-23，使用者決定）

- 使用者決定：seller 的三個 persona 用 SP-D3 的寫法，倍數 **1.3、1.2、1.15**，不放 1.5 倍。
- 依據（已驗證的事實）：1.5 倍在 R101（E6）、§7.2a 的 CPU 模擬、R104（E7）三次都是三個倍數中平均利潤最低的；R104 裡 1.3 與 1.15 倍的平均利潤接近（$291、$290）。
- 新增 `personas/np_sp_f3.md`（registry `np_sp_f3`，sha256 `10396d4f5523843a99476e944704702441ae3b6b4dec23cf0ae64ce3e4202b61`）：S-D3 的凍結文字只把規則 1 的「1.3 x」換成「1.2 x」，其餘逐字相同；round 4、5 的倍數一樣是 0.95、0.85。

| 提交用 persona | 檔案 | round 1–3 | 真實市場測過 |
|---|---|---|---|
| 1.3 倍 | `personas/np_sp_d3.md` | 1.3 | R104（E7） |
| 1.2 倍 | `personas/np_sp_f3.md` | 1.2 | **沒有** |
| 1.15 倍 | `personas/np_sp_e3.md` | 1.15 | R104（E7） |

- 限制：1.2 倍沒有在任何市場（真實或模擬）跑過；它落在兩個測過的倍數之間、文字相同，推論它的行為介於兩者之間，但這是未驗證的推論。這一階段的 GPU 規劃（約 20）已用 19.59，沒有再驗證。
- 尚未做：把這三個檔放進提交用的 agent 目錄（`agents/` 不在這個計畫的修改範圍內，等使用者指示）；seller LoRA 維持未訓練的 identity。

