# 下一階段實驗計畫 03：修正 seller persona 的執行失誤（A 改文字 ＋ B 開 thinking）

- 日期：2026-12-22
- 狀態：**使用者 2026-12-22 核准**（E7 可當開發用市場、R103 上限 7.0 GPU-h、降價規則由 CPU 模擬決定、SP-D2 文字方向）；SP-D2 定稿文字使用者 2026-12-22 同意凍結（registry `np_sp_d2`，sha256 `956a8ff2…28ba1cc5`）；R103 尚未執行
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
