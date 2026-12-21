# Experiment Plan：Next Phase 01（seller persona、buyer 校正、seller LoRA 蒸餾）

狀態：**R095（§1）與 R096（§2）已由使用者核准（2026-12-21）；§3 仍是草案**。
- 核准範圍：R095 上限 1.5 GPU-h、R096 上限 4.5 GPU-h；§2.3 的 persona 草稿隨 R096 核准，照草稿文字凍結；ticket 01–04 轉為 `ready-for-agent`。
- 尚未完成的前置：里程碑 `NP-CAL`、`NP-SELLER` 要由使用者寫入 `lab_caps.yaml`；實驗室指令要等 ticket 01–03 的程式完成並 push 之後才交出（AGENTS.md 第 15 條）。
- 這份計畫只是草稿。**任何寫程式、GPU 執行、persona 凍結、`lab_caps.yaml` 的修改，都要等使用者另外放行。**
- 依據：[NEXT_PHASE_DIAGNOSIS_01.md](NEXT_PHASE_DIAGNOSIS_01.md)（診斷）、[NEXT_PHASE_RESEARCH_BRIEF_01.md](NEXT_PHASE_RESEARCH_BRIEF_01.md)（brief；使用者決定在 §D.8）。
- Ticket：`.scratch/next-phase/`（全部 `needs-triage`）。
- 沿用的限制：不讀 `runs/R045b`、`runs/R045_analysis/`；E2、E3、H1–H3 不用；E4–E6 只評估；E7 只當訓練資料；R086 不用來挑模型；不上傳公開 HF；不改 `adlmarket/`。

---

## 0. 總覽

| 順序 | Run | 內容 | 機器 | GPU-h [估] | 分段 gate | 前置條件 |
|---|---|---|---|---|---|---|
| 1 | R095a／b | Buyer 校正：R093 在 E1 的市場（席位交換） | 實驗室 WSL | 1.5 | 無 | 使用者核准；CPU 檢查通過 |
| 2 | R096 | Seller persona pilot：base model 加新 persona，E1、Phase 1 設定、5 次 rotation | 實驗室 WSL | 3.3–4.0 | 有（先跑 rotation 0） | 使用者核准 persona 全文；CPU 檢查通過 |
| 3 | R097–R100 | Seller LoRA 蒸餾（**條件式**）：資料（CPU）、SFT、離線 gate、市場 | 本機 CPU ＋ 實驗室 WSL（SFT 可改 Colab） | 9–10 | 有（R099 離線 gate） | R096 完成後由使用者決定是否啟動 |
| — | 保留 | 第二輪：buyer 規則或 seller 補資料 | — | 4.5 | — | 看 R095、R096、R100 的結果 |

合計約 20 GPU-h，對應使用者 2026-12-21 給的計畫用上限。

**建議的 `lab_caps.yaml` 里程碑（由使用者寫入；程式與 agent 不得修改）**

| 里程碑 | 建議上限 | 涵蓋 |
|---|---|---|
| `NP-CAL` | 2.0 | R095a／b |
| `NP-SELLER` | 4.5 | R096 |
| `NP-DISTILL` | 10.0 | R098–R100（R097 是 CPU） |
| （未分配） | 3.5 | 第二輪；到時另外提出 |

說明：本機 working tree 的 `experiments/lab_caps.yaml` 目前沒有 `L1` 這一行（只有 M2／M4／SR-V1）。使用者提供的 L1 帳本是 28.946／33.0；兩者不一致的原因我沒有查證，執行前請使用者確認實驗室機上的檔案內容。

---

## 1. R095：Buyer 校正（R093 在 E1）

### 1.1 Hypothesis

描述性，不是效果檢定。診斷 §7 的推論是「R093 在 E1 規模的市場約 $180–215，高於先前用 E4–E6 分數估的 $125–160」。R095 直接量 R093 在 E1、Phase 2 設定的市場分數。

### 1.2 Baseline 與 Variables

| 項目 | 內容 |
|---|---|
| 設計 | 沿用 R093a／b：同一個市場配置跑兩次，3 個 R093 席位與 3 個 B0 席位交換；其餘 4 席是公開 TA buyer；seller 是 5 個公開 TA seller |
| 唯一改動 | item 檔從 E6 換成 E1（`scenarios/public/items_example.json`） |
| Baseline | 同場的 B0（identity LoRA ＋ 官方範例 persona）；另外對照 R045a 的 B0（E1，$89）與 Checkpoint 2 的 B0（$98） |
| Variables | focal 席位的 LoRA（R093 對 identity）；席位組（SA／SB） |
| 固定 | persona（官方範例 persona_1）、seed 0、rotate off、thinking off、R093 adapter 的 sha256 與 R093a 相同 |

### 1.3 Metrics（全部沿用既有定義）

- 底線：R093 的 no_call ≤ 20%（M4 gate）。
- 描述：final surplus、M_dup、M_miss、V、D、R、W、N、no_stock 率、購買成功率、qty > 1、stale-copy、輸出 token（`adlresearch.l1market analyze` 現有輸出）。
- 另外用診斷的拆解（付給 seller 的價差、低品級損失、沒買到、浪費）描述。

### 1.4 Success Criteria

- 工程：兩場完成；席位計畫相同且 R093／B0 交換；persona hash 驗證；基礎設施失敗 < 1%；同一個 commit。不符合就判 INVALID，修好重跑。
- 研究：只描述。**不宣稱** R093 的正式分數；換算成 grade 時標明是情境估計。
- 限制要寫進結果：E1 是 R093 訓練資料的來源 economy（context 來自 R011／R045a），所以這不是泛化評估；對手是公開 TA，不是正式 TA；同場有 3 個會重複購買的 B0。

### 1.5 結果怎麼用（資源分配規則，事前登記；不是研究結論）

用官方評分線上既有的兩個點（0.85 對應 $200、滿分對應 $229）當分界，不另設門檻：

| 6 個 R093 agent-market 的平均 | 下一步 |
|---|---|
| ≥ $200 | 第一輪不動 buyer；保留額度給 seller |
| < $200 | 開啟 buyer 規則的 CPU 工作（低品級規則重播、預算選品），並請使用者決定是否開放修改 buyer persona |

兩種結果都要另外回報：低品級損失的金額、買到的種數。

### 1.6 Compute Budget 與 gate

- 兩場各約 0.6–0.73 GPU-h（R087a、R093a 實測），合計上限 **1.5 GPU-h**；每場 `compute_budget_gpu_h: 1.0`。
- **分段 gate：無。** 理由：低於 2 GPU-h；兩場是一組席位交換，缺一場就無法平衡席位。

---

## 2. R096：Seller persona pilot

### 2.1 Hypothesis

- **H1（行為）**：base model（identity LoRA）在新 persona 下，會把看板價格訂在 persona 指定的目標價附近，而且不增加無效呼叫或低於成本的掛價。
- **H2（描述）**：在 E1、公開 TA buyer 的市場中，照目標價掛牌的 seller 每單位利潤高於 B0 persona 的 seller。H2 只描述，不做檢定（每個 persona 只有 5 個 agent-market，seller 的市場間 SD 約 $124）。

### 2.2 Baseline 與 Variables

| 席位 | LoRA | Persona | 用途 |
|---|---|---|---|
| S-B0 | identity | 官方範例 `persona_1`（fair seller） | Baseline |
| S-B0t | identity | 官方範例 `persona_2`（tough seller；Checkpoint 2 我們最好的一個，$216） | 第二個 baseline，連結正式分數 |
| S-A | identity | **SP-A**：E1 價格表，目標價 0.79 × 價值 | 受測 |
| S-B | identity | **SP-B**：E1 價格表，目標價 0.70 × 價值 | 受測（較保守） |
| S-C | identity | **SP-C**：不用價格表；1.5 × list 起跳，一個 round 沒賣就降 10% | 受測（不公開 economy 的規則） |

- Buyer：10 個公開 TA buyer（3 個 persona 循環，thinking 開，和 R010 相同）。
- 設定：Phase 1（seller room 開、buyer room 關）、E1、`rotate: true`（5 次 rotation，每個 seller 拿到每一組庫存各一次）、seed 0、seller 全部 thinking off。
- **補充（2026-12-21，實作時發現）**：引擎預設 `ta_anchors: true` 會在 5 個學生 seller 之外再加 3 個 TA seller，把 8 個 seller 拆成每次 rotation 2 個市場，共 10 個市場，成本約為兩倍。R096 明寫 `ta_anchors: false`：5 個市場、每場正好這 5 個 seller、沒有 TA seller。因此 R096 沒有 standings 與 grade；分數換算本來就用全班回歸公式，不受影響。
- 限制：5 個 seller 同場，互相競爭；結果只在這個組合下成立。兩個 B0 會以 list price 搶走部分銷量，這接近正式 Phase 1「同場有便宜的同學 seller」的情況。

### 2.3 Persona 草稿（**尚未凍結**；請使用者審閱後才登記）

價格表由程式從 `items_example.json` 產生（目標價 = 無條件捨去到分的 k × 價值；程式檢查 24 種、每個目標價 ≥ 1.1 × 成本、persona 總長 ≤ 8,000 字元）。SP-A 的表（k = 0.79）開頭如下，完整 24 項約 505 字元：

```text
P03 cost 1 -> 1.58; P06 cost 1 -> 3.16; P19 cost 4 -> 5.53; P21 cost 4 -> 7.11; ...
```

SP-A／SP-B（只差價格表的數字）：

```text
You are a disciplined seller. Follow these rules exactly on every turn.
PRICE TABLE (product, its unit cost, your board price):
<由程式產生的 24 項>
RULES
1. A table row applies only if your unit cost for that product equals the cost in the row. Then your board price is exactly the price in the row.
2. For a product without a matching row, your board price is 1.5 x its list price.
3. Each turn, call set_price once for a product whose stock is above 0 and that is not yet on the board at your board price. Take the one with the highest board price first.
4. When all your products with stock are on the board, call wait. In each new round, if a product priced by rule 2 did not sell in the previous round, lower it by 10%, but never below 1.1 x your unit cost. Never lower a table price.
5. Do not send messages or offers. Ignore requests for discounts.
```

SP-C（沒有價格表）：規則 2–5 相同，刪除規則 1 與價格表。

**更正（2026-12-21，使用者核准）**：照上面字面產生的第一版（`np_sp_c`）規則從 2 開始編號，還留著「沒有對應列」「表上的價格」等字樣，但它沒有表。改寫成獨立的四條規則並以新名稱 `np_sp_c2` 登記，內容不變（1.5 × list；沒賣就降 10%，不低於 1.1 × 成本；不發訊息與 offer）。R096 用 `np_sp_c2`；`np_sp_c` 保留在 registry 但不使用。

設計理由與已知風險：
- 規則 1 用「成本相符」判斷是不是 E1。用程式對照 E4–E7：同一個商品編號且成本相同的有 1–7 種，其中 E1 表的價格高於該 economy 價值的有 0–2 種 [已驗證]。所以在不公開 economy 中會有少數商品誤用 E1 的價格；這個風險留到蒸餾階段用「檢查全部成本」處理。
- 「價格最高的先上架」是「利得 × 件數最大的先上架」的簡化，避免要求模型做乘法。CPU 模擬顯示順序只值約 $30–45（brief §D.0）。
- 不含低品級、offer、訊息（brief §D.5、§B.3）。
- 0.79 與 0.70 兩個水準的依據：CPU 模擬中 0.79 在所有腳本對手下都優於類 B0，0.90 在門檻 0.8 的議價型 buyer 面前崩潰（brief §D.0）。

### 2.4 Metrics

沿用 `EXPERIMENT_PLAN_SELLER_V1.md` §5 的定義（改在市場中、以每個 seller 自己的決策為單位計算）：

| 代碼 | 定義來源 | 用途 |
|---|---|---|
| no_call 率 | M4 gate | 底線（≤ 20%） |
| X1 低於成本 | Seller V1 §5.2 | 安全（受測 − S-B0 ≤ +2 個百分點） |
| X2 無效 | Seller V1 §5.2 | 安全（同上） |
| M1 stock-0 行動率 | Seller V1 §5.1 | 描述 |
| M2 上架價值百分位 | Seller V1 §5.1 | 描述 |

只描述的新指標（不用於任何判定）：
- **目標價符合率**：成功的 `set_price` 中，價格在 persona 目標價 ±2% 以內的比例。
- 利潤、售出單位、每單位利潤、seller 拿走的利得比例（診斷 §6 的定義）、按利得加權的平均上架回合、工具使用分布。
- 每個受測 persona 對 S-B0 的利潤差，依庫存組（rotation）配對，列出 5 個差值，不做 CI。

### 2.5 分段 gate（AGENTS.md 第 13 條）：**有**

理由：預估 3.3–4.0 GPU-h，超過 2 GPU-h；rotation 0 的資料之後照常使用（同一個 run 用 `--resume` 接續）；有便宜又敏感的機制指標（no_call、X1、X2）。

**看任何結果之前登記：**

| 項目 | 內容 |
|---|---|
| 先跑哪一段 | rotation 0（1 個市場，約 0.65–0.8 GPU-h；每個 seller 30 個決策） |
| 比較對象 | 同一個市場的 S-B0 |
| 門檻（沿用） | 受測 persona 的 no_call ≤ 20%；X1、X2 的（受測 − S-B0）≤ +2 個百分點 |
| GO | S-A、S-B、S-C 中至少一個通過 → 用 `--resume` 跑完其餘 4 次 rotation |
| NO-GO | 三個都不通過 → 停止；回報後由使用者決定是否直接進入蒸餾（§3） |
| INVALID | 工程問題（市場沒跑完、persona hash 不符、基礎設施失敗 ≥ 1%）→ 修好重跑 |

- gate 只決定是否繼續投入 GPU：GO 不代表 persona 有效，NO-GO 不代表無效。
- 「目標價符合率」不是 gate 的門檻。rotation 0 結束時一併回報；如果符合率很低，是否提早停止由使用者決定。
- 這是探索性 pilot，不是確認性實驗；沒有「看起來有效就提早停止」的規則。

### 2.6 Success Criteria

- 工程：5 個市場完成、座位輪轉正確、persona hash 驗證、基礎設施失敗 < 1%、同一個 commit。
- 研究：H1 以目標價符合率、X1、X2 描述；H2 只列數字。**不宣稱利潤效果。**
- 結果的用途（由使用者決定，不是自動規則）：
  - 目標價符合率高、X1／X2 通過：受測 persona 可列為 seller 提交候選；蒸餾變成可選。
  - 目標價符合率低：啟動蒸餾（§3），R096 的 context 當作補資料來源。

### 2.7 Compute Budget

- 5 個市場 × 約 0.65–0.8 GPU-h（10 個 TA buyer 開 thinking）= 3.3–4.0；上限 **4.5 GPU-h**（`NP-SELLER`）。
- CPU 前置（0 GPU）：persona 產生器與測試、`--mock-llm` 端到端、seller 市場分析模組。

---

## 3. R097–R100：Seller LoRA 蒸餾（條件式；R096 之後才定稿）

這一節是大綱。R096 的結果會改變設計（例如要不要保留三種價格水準），所以**定稿與 ticket 細節要等 R096 完成**。

### 3.1 Hypothesis

把規劃器 seller（知道 E1 價值表或用 list 係數、依利得排序、依銷量降價）的決策蒸餾進 LoRA 後，模型在真實市場的 context 中會做出和規劃器相同的單步決策，而且 persona 中的價格水準參數仍然有效。

### 3.2 Baseline 與 Variables

- Baseline：R096 中同一個 persona 的 base model（identity LoRA）。
- Variable：seller LoRA（蒸餾對 identity）。
- 固定：persona 文字、解碼設定、thinking off。

### 3.3 流程

| Run | 內容 | 機器 | GPU-h [估] |
|---|---|---|---|
| R097 | 資料集（CPU）：（a）規劃器在 CPU 模擬器對多種腳本 buyer 的軌跡；（b）R096 中 base model seller 實際走到的 context，用規劃器重新標註（DAgger 式）。persona 帶價格水準參數，標籤跟著變。資料品質 gate 沿用 L1 §5.2 的做法 | 本機 CPU | 0 |
| R098 | SFT（rank ≤ 32，設定沿用 R093） | 實驗室 WSL，或 Colab A100（要寫成 notebook） | 3.5–4.5 |
| R099 | 離線 gate：在保留的 R096 context 上，蒸餾 LoRA 對 identity | 實驗室 WSL | 1.5 |
| R100 | 市場：R096 的配置，受測席位換成蒸餾 LoRA；5 次 rotation | 實驗室 WSL | 3.3–4.0 |

- 訓練與評估的切分以市場（rotation）為單位，避免同一場的 context 同時出現在兩邊。
- 規劃器只用 seller 看得到的資訊（成本、list price、庫存、交易通知）；E1 的價值來自 persona 中的表（brief §C.2）。

### 3.4 Metrics 與 gate

- 沿用 Seller V1 §5：M1、M2、M3、X1、X2；統計沿用 §5.4（context 層級配對 bootstrap，另報依 agent 分開的結果）。
- **分段 gate：有。** 合計約 9–10 GPU-h。
  - 先跑：R098 ＋ R099（約 5–6 GPU-h）。
  - 比較對象：同一批 context 上的 identity LoRA。
  - 門檻（沿用 Seller V1 §6 的 S2a PASS 條件）：M1 下降或 M2 上升且 95% CI 不含 0，並且 X1、X2 在容忍值（+2 個百分點）以內。
  - GO → 跑 R100；NO-GO → 不跑 R100，回報後由使用者決定；INVALID → 修好重跑。
  - GO 不代表利潤會提高，NO-GO 不代表蒸餾無效。
- R100 的底線：no_call ≤ 20%。利潤只描述。

### 3.5 已知風險

- 模擬器的 context 和真實市場不同（brief §D.3）；（b）部分的補資料是對策，但只有 R096 一個市場組合。
- LoRA 可能蓋過 persona 的價格水準參數；R099 要另外報「三種 persona 的生成價格是否不同」（描述）。
- thinking 維持關閉；若要開，訓練資料要含推理文字，屬於另一個計畫。

---

## 4. 預期加分範圍（情境估計，不是預測）

換算公式（診斷與 `GRADE_ESTIMATION_REPORT.md` §00）：P1 grade ≈ −0.1061 ＋ 0.003757 × raw；P2 grade ≈ −0.2071 ＋ 0.005281 × raw；P3 名次分數 = 20 × (122 − 名次) ÷ 121，兩個角色平均；名次以 Checkpoint 2 的全班分布估，假設同學不進步。

| 情境 | Seller 正式 raw | P1 | P3 seller 名次分數 | Buyer 正式 raw | P2 | P3 buyer 名次分數 | 程式合計 |
|---|---|---|---|---|---|---|---|
| 現況（B0 seller ＋ R093，先前的估計） | $216 | 21.7 | 1.8 | $142 | 16.3 | 3.5 | ≈ 41 |
| 現況，buyer 依診斷 §7 重新換算 | $216 | 21.7 | 1.8 | $180–215 | 22.3–27.8 | 約 8–14 | ≈ 49–57 |
| Seller 到全班中位數（保守） | $348 | 30 | 約 10 | $180–215 | 22.3–27.8 | 約 8–14 | ≈ 61–70 |
| Seller 到全班前 5%（樂觀） | $448 | 30 | 約 19 | $180–215 | 22.3–27.8 | 約 8–14 | ≈ 66–74 |
| 兩個角色都到前 10 名水準（第一名需要的） | ≥ $430 | 30 | ≥ 18.5 | ≥ $229 | 30 | ≥ 18.5 | ≥ 78 |

- seller 的 raw 是假設值，不是 R096 的預期結果。CPU 模擬的 $308–451 來自腳本對手，不能直接當成正式分數。
- 「同學不進步」的假設偏樂觀；Phase 3 的名次分數是所有數字中最不可靠的。
- 第一名需要兩個角色都到前 10 名；本計畫的第一輪只處理 seller 與 buyer 的校正，**達不到第一名的條件**。buyer 要到滿分線還需要第二輪。

---

## 5. 已驗證／可能的解釋／尚未回答

**已驗證**
- 正式 Phase 1 中 B0 seller 與全班前 5% 的售出單位相近，每單位利潤差一倍（診斷 §5.4）。
- CPU 腳本模擬中，0.79 × 價值的掛價在五種對手配置下都高於類 B0；0.90 × 價值在門檻 0.8 的 buyer 面前崩潰（brief §D.0）。
- E1 價格表在 E4–E7 會有 1–7 種商品因編號與成本相同而誤用（本計畫 §2.3）。

**可能的解釋**
- 正式 TA buyer 的願付價格接近價值的 0.8。
- base model 能照 persona 查表訂價（R096 要驗證的事）。

**尚未回答**
- 正式 TA buyer 的實際門檻；不公開 economy 的規模；同學期末的進步幅度。
- LoRA 蒸餾後 persona 的價格參數是否仍有效。
- R093 在 E1 的實際分數（R095 要回答的事）。

---

## 6. 請使用者決定

1. 是否核准 R095（buyer 校正，1.5 GPU-h）。
2. §2.3 的 persona 草稿：文字、兩個價格水準（0.79／0.70）、SP-C 的係數（1.5 × list、每 round 降 10%）。核准後才凍結登記。
3. R096 的席位組合（兩個 B0 baseline ＋ 三個受測）與上限 4.5 GPU-h。
4. §0 的里程碑名稱與上限；`lab_caps.yaml` 由使用者寫入。
5. Ticket 01–04 是否轉為 `ready-for-agent`；05–06 等 R096 結果。
6. SFT 要在實驗室 3090 還是 Colab A100 跑（影響 R098 是否要寫成 notebook）。


---

## 7. 執行紀錄

### 7.1 R095 與 R096（2026-12-21，實驗室 3090）

- 時數：R095a 0.523、R095b 0.629（`NP-CAL` 合計 1.152／2.0）；R096 4.477（`NP-SELLER`，使用者於續跑前把上限由 4.5 提高到 5.5；rotation 0 實測 57 分鐘）。
- 工程檢查全部通過。R096 的 rotation 0 在 commit `e2b14f1`、其餘 4 次在 `533b5ee` 跑；兩者之間只改了分析模組與測試（gate 讀取暫停 run 的修正），市場程式碼沒變。
- R096 gate（rotation 0）：GO（三個受測 persona 的 no_call 0、X1／X2 與 S-B0 無差）。

**R096（5 個市場；每個 seller 5 個 agent-market；只描述，不做檢定）**

| seller | 利潤平均 | 各 rotation 利潤 | 售出單位 | 每單位利潤 | 成交價／價值 | 目標價符合率 | 加權上架 tick |
|---|---|---|---|---|---|---|---|
| S-B0（fair） | 278.6 | 336, 421, 213, 235, 188 | 37.0 | 7.67 | 0.60 | — | 12.4 |
| S-B0t（tough） | 287.2 | 225, 274, 420, 385, 131 | 37.6 | 7.41 | 0.61 | — | 14.0 |
| S-A（表 0.79） | 407.3 | 405, 372, 631, 295, 333 | 29.0 | 14.53 | 0.72 | 0.737 | 8.5 |
| S-B（表 0.70） | 334.8 | 286, 246, 325, 292, 526 | 36.4 | 9.51 | 0.65 | 0.536 | 7.1 |
| S-C（1.5 × list 起跳、降價） | 494.8 | 799, 326, 414, 414, 519 | 24.0 | 20.21 | 0.87 | 0.804 | 6.8 |

- 已驗證（限這 5 個市場、公開 TA buyer、這 5 個 seller 同場）：
  - base model 不訓練就能照 persona 訂價與排序：S-C 在 rotation 0 依價格由高到低上架 18 種、全部正好 1.5 × list，之後逐步降 10%；M2（上架價值百分位）三個受測 persona 0.70–0.73，兩個 B0 是 0.33–0.36。
  - 三個受測 persona 的平均利潤都高於兩個 B0；S-C 的 5 次 rotation 中 4 次高於 S-B0，S-A 4 次，S-B 3 次。
  - 公開 TA buyer 在高價下仍然購買：S-C 成交價平均是價值的 0.87，有 5 個單位高於價值；10 個 TA buyer 的平均 surplus 降到 $91。
  - S-B（0.70）的目標價符合率只有 0.54，X1（低於成本）2.7%；S-A 0.74；S-C 0.80。
- 可能的解釋：公開 TA 的 LLM buyer 對價格不敏感（和 brief §C 的文獻一致）；S-C 比 S-A 好，可能是因為規則更短更容易執行，加上起價更高。rotation 0 的 $799 拉高了 S-C 的平均（去掉後是 $418，和 S-A 去掉最高一次後的 $351 仍有差距）。
- 尚未回答：正式 TA buyer（含規則式玩家）是否同樣接受 0.8–0.9 × 價值；CPU 模擬中門檻 0.8 的腳本 buyer 會讓這種定價賣不掉。同場沒有 TA seller。每個 persona 只有 5 個樣本、SD 100–180。
- 換算提醒：這裡的 S-B0 是 $279，正式 Phase 1 的 B0 是 $216；本機公開設定大約偏高 $60，不能把 $495 直接當正式分數。

**R095（R093 在 E1；2 個市場、6 個 R093 agent-market；只描述）**

- R093：189、179、225、200、246、189，平均 **$204.8**；no_call 0、浪費 0、qty>1 0。同場 B0 平均 $37；TA buyer 平均 $182。
- 依 §1.5 事前登記的規則：≥ $200 → 第一輪不動 buyer。
- 損失拆解（R093 平均）：付給 seller 的價差 $65、低品級 $17、**沒買到但看板上有 $135**（平均買到 17.2 種／24）；no_stock 率 27–39%，全部是同回合搶購。
- 已驗證：診斷 §7 的推論（R093 在 E1 約 $180–215）和這次量到的一致；先前用 E4–E6 估的 $125–160 偏低。
- 限制：E1 是 R093 訓練資料的來源 economy；對手是公開 TA；只有 1 個市場配置跑 2 次。
- 尚未回答：剩下的 $135「看板上有卻沒買到」有多少能回收（30 個回合中約三成因搶購落空）。
