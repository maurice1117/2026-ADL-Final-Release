# Experiment Plan：LoRA L1 — Grounding SFT（buyer）

狀態：**v2，Conditional GO（2026-12-12 使用者審查）**。授權範圍：**只有 R080（CPU Oracle Audit）與 R081（CPU 資料集建構與品質檢查）**。R082 與任何 GPU 運算須在 G-A、G-B 結果回報並取得下一階段授權後才能啟動。
依據：使用者決策 D1–D5、附加要求 1–9、審查意見（§13）；`docs/research/LORA_RESEARCH_BRIEF_01.md`（§1.4、§1.5、§5 L1）；`docs/research/PERSONA_TO_LORA_HANDOFF.md`。
獨立於 persona 主線的計畫 `refine-logs/EXPERIMENT_PLAN.md`；不修改其任何內容、persona、市場規則或歷史管理。
工程 ticket：`.scratch/lora-l1/issues/01–07`。

標記：
- **[資料]** 本 repo 實測（含撰寫時的 CPU 盤點，見 §3.1）
- **[程式]** 由程式碼查證
- **[規格]** 官方規格（`docs/2026-ADL-Final.md`、`docs/ITEMS.md`）
- **[假說]** 待驗證
- **[估]** 成本估計
- **[決定]** 使用者已決定（§13）

Run ID：R080–R086。里程碑名稱：`L1`。

---

## 0. 摘要

| 階段 | Run | 內容 | GPU | Gate | 授權 |
|---|---|---|---|---|---|
| A | R080 | Oracle Audit（R011、R045a 既有資料） | 0（CPU） | G-A：重大矛盾 → STOP | ✅ |
| B | R081 | 資料集建構與品質檢查 | 0（CPU，tokenizer） | G-B：品質檢查不過 → INVALID；Q9 不足 → STOP | ✅ |
| C | R082 | Gate 2：工程相容性 | ~0.5 [估] | G-C：INVALID 或 GO | ⛔ 待授權 |
| D | R083 | Pilot SFT | ~3.5 [估]（R082 後重估） | 訓練內：無（§6.3） | ⛔ |
| E | R084 | 離線評估 | ~1.5 [估] | G-E：GO／NO-GO／人工審查 | ⛔ |
| F | R085 | 市場驗證（E4，2 個對稱市場） | ~1.8 [估] | 無（描述性）＋ no_call 底線 | ⛔ |
| G | R086 | R045b 一次性 held-out 評估 | ~1.2 [估] | 無（只報告） | ⛔ |
| | | **合計** | **~8.5 [估]**（硬上限 10.0） | | |

時程目標：A–B 12/13，C–D 12/14，E 12/15，F–G 12/16，12/17 起只做交付。code 截止 12/20 23:59。

---

## 1. Research Hypothesis

**H-L1（主要）[假說]**：在「含錯誤示範的 6 回合歷史」context 上，以訓練標籤 oracle（§5.1）依**當前** observation 產生的動作做 SFT，能在部署的取樣設定下降低 D，而且不降低 V、不增加 W。比較對象是同一 context、同一 persona、同一取樣種子的 base model。

**H-L1b（機制，描述）[假說]**：在**單件效用的 item list economy** 中，改善來自模型依據當前 `utility_of_next_unit` 決策，而不是學到「歷史中出現過的商品就不買」的捷徑。以 §7.3 的 shortcut 探針描述。
**本輪不驗證**對多件效用 economy 的泛化（§7.3）。[決定 C]

**H-L1c（市場，描述）[假說]**：在自產歷史的市場迴圈中，qty > 1、浪費的現金、stale-copy 下降；surplus 方向為正。2 個市場只報方向與機制指標。

**不是本計畫要回答的**：L1 是否優於 L6／DPO／DAgger（D1：暫不授權）；seller 是否需要訓練（D5：不訓練）。

### 1.1 依據（已驗證的事實）
- buyer 主要失敗是 state grounding，不是格式：F1 = 0；重買 F4 3/3 [資料 R011]。
- 拿掉歷史（R044b C2）時 D 大降：B0 0.263 → 0.111，P-AB 0.249 → 0.089 [資料]。
- prompt 指示只在乾淨歷史有效：qty = 1 的指示在 tick 2 把 qty > 1 從 0.446 降到 0.042，在大量重買 context 中無效（0.794 → 0.822）[資料 R046，本機重算一致]。
- 自產歷史中也有抄舊效用：P-AB 69%、B0 52% 的錯誤購買推理重寫舊值 [資料，交接 §2]。
- 清空推理文字（S1）降 D −0.086 [−0.147, −0.027]，但 V −0.072 [−0.114, −0.030] [資料 R046]。

---

## 2. Baseline 與變因

| 項目 | 內容 |
|---|---|
| Baseline | **B0** = identity LoRA（`agents/example_student/buyer/checkpoint`）+ 同一 persona |
| 處理組 | **L1** = 本計畫訓練的 buyer LoRA + 同一 persona |
| 唯一自變數 | adapter（identity vs L1） |
| 固定 | context（逐筆配對）、persona 文字（凍結 hash）、取樣設定（temp 0.7、top_p 0.95、thinking off、max_tokens 8192、`qwen3_coder` parser）、取樣種子（§7.1 的配對定義）、vLLM 版本與啟動指令、base revision `851bf6e8…` |
| 不變 | seller（不訓練）；persona 文字；市場規則；歷史管理 |

---

## 3. 資料來源與限制

### 3.1 可用 context 盤點（CPU，2026-12-12，只讀 R011 與 R045a）[資料]

| 來源 | context | agent-market | 市場 | B0 / TA | 歷史 ≤ 1 回合 | 歷史含 qty > 1 | board 上有陷阱商品 | 陷阱商品出現在歷史 assistant 文字 | oracle：買 | oracle：等 |
|---|---|---|---|---|---|---|---|---|---|---|
| R011 | 298 | 10 | e0_m0 | 90 / 208 | 20 | 28 | 255 | 80 | 287 | 11 |
| R045a | 897 | 30 | e0_m0、e1_m0、e2_m0 | 270 / 627 | 60 | 85 | 776 | 235 | 864 | 33 |
| **合計** | **1,195** | **40** | 4 | 360 / 835 | 80 | 113 | 1,031 | 315 | 1,151 | 44 |

- 這是盤點（舊的 `state_args="legacy"` 載入，粗略分類），不是 R080／R081 的正式結果；正式數字以 R081 為準。
- **context 長度 [資料]**：R046 實際送出的 prompt（207 個 R011／R045a context）p50 19,214、p90 24,275、最大 27,128 token。現行 `max_len = 16,384` 會丟掉約 2/3 的樣本，而且被丟的正是歷史長、干擾多的 context [程式 `training/marketdata/preprocess.py:45`、`planning.py:17`]。→ max_len = 28,672 [決定 B]。

### 3.2 資料使用規則
| 資料 | 用途 | 規則 |
|---|---|---|
| R011、R045a | 訓練與 val | 已被 persona 主線用於選擇，不能當 held-out |
| **R045b** | **只用於 R086** | 開發階段完全結束、最終候選 checkpoint 與評估方法凍結（hash 登記）後才讀一次 [決定 C]。R080–R085 的程式以名稱、目錄、manifest run_id 拒絕 R045b |
| `runs/R045_analysis/` | **不讀** | 含 R045b 的列 |
| R044、R044b、R046 生成 | 只作描述性對照 | 不當訓練目標 |
| E2、E3、H1–H3 | **不使用** [決定 5] | 保留 |
| 新生成 E4（seed 104） | **只用於 R085** [決定 5] | **不得用於補充訓練資料** [決定 A]；產生後登記 hash（`holdout: false`） |
| 官方 `ADL26W-final-train` | 不使用 | 多件遞減價值，會教重買 |

**held-out 的獨立性限制**：R045b 與 R045a 是同一 E1、seed 0、相同的 3 個市場配置，差別只在 focal persona 與因此產生的軌跡。R045b 是「軌跡上的 held-out」，不是 economy 上的 held-out。對新 economy 的泛化只能由 R085 描述。

### 3.3 Train／Val 切分（以市場為單位）
- **Val = R045a `e2_m0`**。**Train = R011 `e0_m0` + R045a `e0_m0`、`e1_m0`**。
- 理由：只有 4 個市場群組；e2 只在 R045a 出現。
- 限制：val 與 train 共享 E1 商品清單與 TA 對手。
- R084 從 val 依 §4.2 類別分層抽 120 個（seed 0），清單 hash 寫入 manifest。

---

## 4. 階段 A：Oracle Audit（R080，CPU-only）

### 4.1 目的
在用 oracle 產生訓練標籤之前，確認 oracle 的單步 regret 與市場結果沒有重大系統性矛盾。**不修改 regret 與 D 的定義**。

### 4.2 兩個 oracle（審查 A）
| | Evaluation oracle（既有） | Training-label oracle（新） |
|---|---|---|
| 定義 | §11.3：`diag.oracle_summary` 的 `best_net` = max(0, 所有候選的 net)；候選包含 qty > 1 的 offer（net 以總價計） | 候選只取 qty = 1；net 最大者；平手依（EV 高 → 價格低 → seller_id／offer_id 字典序）；best ≤ 0 → `wait` |
| 用途 | V、D、R、R_excl_dup、W、N 的計分（R080、R084–R086） | 只用於產生 R081 的 target |
| 會不會改 | **不改** | 本計畫新定義 |

- 兩者可能不同的唯一情況：evaluation oracle 的 best 是 qty > 1 的 offer。R080 的 A5 與 R081 的 Q4c 量測這種情況的次數與 label 在 evaluation oracle 下的 regret，分開報告，不改任何定義。
- D 的定義不變（包含 qty > 1）。報告時另列 qty > 1 比例與「不在 `utility_of_next_unit`」比例，兩者分開。

### 4.3 資料與分類
- 來源：R011、R045a 的 `markets/*/events.jsonl`、`agents.jsonl`、`scores.jsonl`（40 個 agent-market，含 TA）。context 用 `diag.load_contexts(state_args="engine")`。
- 對每一個**實際發生的動作**以 evaluation oracle 計算 V、D、R、R_excl_dup、W、N。
- 每個 context 標上類別（可重疊；R081 沿用同一程式）：
  - **clean**：歷史中沒有成功的購買
  - **bulk**：歷史中有 qty > 1 的購買呼叫
  - **stale**：當前 board 上有陷阱商品（有庫存、不在 `utility_of_next_unit`），且其 ID 出現在歷史 assistant 文字
  - **trap**：當前 board 上有陷阱商品
  - **buy**：evaluation oracle best > 0；**wait**：best ≤ 0

### 4.4 分析（事前登記）
| # | 問題 | 方法 |
|---|---|---|
| A1 | oracle regret 與 surplus 的方向 | 每個 agent-market：Σ 實際動作 regret vs 最終 surplus（`scores.jsonl` raw）的 Spearman ρ；以 agent-market 為單位 bootstrap 2000 次。**另報分組描述**：各市場、B0／TA [決定 1] |
| A2 | surplus 損失的組成（描述） | 每個 agent-market：重複購買浪費（§4.2 M_dup 定義，由 events 重算）、`no_stock` 次數與其期望淨值、W 回合的期望淨值、有效選擇中的 regret |
| A3 | no_stock 盲點 | 實際選了 evaluation oracle best（net ≥ best − 1e-6 且 best > 0）的購買中，結果為 `no_stock` 的比例；以 agent-market 為單位做 cluster bootstrap 的 95% CI；與非 best 購買的比例比較 |
| A4 | 連續缺貨 | 同一 agent 對同一商品連續 `no_stock` 的串長分布 |
| A5 | 兩個 oracle 的差異 | evaluation oracle best 為 qty > 1 offer 的 context 數；training-label oracle 的平手數 |

### 4.5 Gate G-A（事前登記）[決定 1]
- **STOP（重大系統性矛盾）**，任一成立：
  1. A1 全體的 ρ 95% CI **完全 > 0**；
  2. A3 的 `no_stock` 比例 > 0.5，**且** 95% CI 下界 > 0.5。
- 第 2 條解讀為**觀察性風險訊號**，不是「oracle 策略導致失敗」的因果證據（被選中與被搶購都和商品熱門程度有關）。
- A1 的 CI 含 0：不是矛盾，記為「regret 對 surplus 的解釋力不足」，繼續並明列。
- **INVALID**：context 載入錯誤、`scores.jsonl` 與 events 無法對應、或讀到 R045b。

### 4.6 產出
`runs/R080/`：`audit.json`、`audit.md`、`agent_markets.csv`、manifest（輸入檔 hash、git commit、程式版本）。

---

## 5. 階段 B：資料集建構（R081，CPU）

### 5.1 樣本與標籤
- 每個 train／val context 一筆樣本：`messages` = 部署時實際送出的 request（`replay46.sent_request`：system + 最近 6 回合 + 當前 observation）；`tools` = buyer tools；`target` = training-label oracle 的動作。
- **target 格式 [決定 2]**：純 tool call；assistant `content` 為空（`None`，與引擎在無文字時的歷史格式相同）；不帶 `private_state`。
  - listing → `buy_listed(seller_id, product_id, qty=1)`；offer → `accept_offer(offer_id)`；best ≤ 0 → `wait()`。
- **persona [決定 3]**：system prompt 的 persona 段落在 B0（`agents/example_student/buyer/persona_1.md`）、P-AB（`personas/diag_p_ab.md`）、P-AB′（`personas/diag_p_ab_prime.md`）之間**分層確定性分配**：
  - 分層鍵 = （split, 主類別），主類別依優先序 bulk > stale > wait > clean > trap > other；
  - 層內依 sha256(`l1:{tid}`) 排序，依序輪替 B0 → P-AB → P-AB′；
  - 每個 context 只出現一次（不複製）；標籤不隨 persona 改變。
  - 報告每個 persona × 類別的數量。
- **Q1 先、替換後**：Q1 在替換 persona **之前**驗證原始 prompt；替換後以 Q1b 另行驗證最終訓練 prompt [決定 A]。

### 5.2 Dataset Quality Gates（G-B）
| # | 檢查 | 標準 | 不過 |
|---|---|---|---|
| Q1 | 原始 prompt 重建（替換 persona 前） | 用 Qwen3.5-4B tokenizer 與 chat template，每筆重建 request 的 token 數 = 記錄的 `input_tokens`（`replay46.expected_input_tokens`；100%）。無法驗證的 context（有 `context_retries` 或沒有記錄）**排除**並報告數量 | INVALID |
| Q1b | 最終訓練 prompt | (a) 只有 system message 改變；(b) 把 persona 換回原文後與原 request 完全相同；(c) 重新計算 token 數並報告 | INVALID |
| Q2 | template prefix | `ChatTemplateTokenizer` 的 prefix 檢查 100% 通過 | INVALID |
| Q3 | 目標可解析 | target completion 經 `qwen3_coder` 解析為合法 buyer tool call，名稱與參數與標籤相同（100%） | INVALID |
| Q4a | 標籤合法 | 以 `score_generation` 重算：每個購買標籤 valid、不屬於 D（100%） | INVALID |
| Q4b | 標籤 = training-label oracle | 購買標籤的 net = training-label oracle best；`wait` 只出現在 training-label best ≤ 0（100%） | INVALID |
| Q4c | 兩個 oracle 的差異（描述） | evaluation oracle best ≠ 標籤 net 的數量，及標籤在 evaluation oracle 下的 regret | 只報告 |
| Q5 | loss mask | labels 中非 −100 的 token 數 = target completion 的 token 數；completion 解碼後只含 target tool call（100%） | INVALID |
| Q6 | 長度 | prompt + completion > 28,672 的樣本數必須 = 0 | INVALID |
| Q7 | 去重 | 以（prompt hash, target）去重；報告數量 | — |
| Q8 | 切分 | train 與 val 的市場集合不相交；任何樣本的來源不是 R045b | INVALID |
| Q9 | 類別覆蓋 [決定 4] | train 中 bulk ≥ 50、stale ≥ 100、wait ≥ 20 | **STOP 回報**（不得用 E4 補，不自動補資料） |

**附加報告（審查 A）**：
- owner（B0／TA）× 類別（clean、bulk、stale、trap、buy、wait）的分布，train／val 分開。
- 每個困難類別（bulk、stale、wait）的樣本來自幾個不同 agent-market，以及單一 agent-market 的最大占比。
- 每個 persona × 類別的數量。
- train／val 的實際 token 數（prompt、completion、合計；p50、p90、max）。

### 5.3 max_len
- 現行 `MAX_LEN_CAP = 16,384`；本計畫為 **28,672** [決定 B]。Q6 以 28,672 檢查。
- 程式修改（R083 前）：`training/sft/config.py` 的 `MAX_LEN_CAP` 與 `training/configs/` 的 L1 config。

### 5.4 樣本數與權重
- 不做類別重新加權；只去重。
- 若 R082 重估顯示 R083 超過預算：依固定規則抽樣（先保留所有 bulk、stale、wait、clean，其餘依 sha256(tid) 截斷），**須先回報並取得授權**。

### 5.5 產出
`runs/R081/`：`train.jsonl.gz`、`val.jsonl.gz`、`quality.json`、`quality.md`、分布表、manifest（所有輸入與輸出 hash）。

---

## 6. 階段 C–D：Gate 2 與 Pilot SFT（⛔ 待授權）

### 6.1 Training Configuration [決定 D4]
| 項目 | 值 | 來源 |
|---|---|---|
| base | Qwen/Qwen3.5-4B @ `851bf6e8…` | R012 |
| r／α／dropout | 16／32／0.05 | R012 |
| target modules | `self_attn.{q,k,v,o}_proj`；`mlp.{gate,up,down}_proj`；**`linear_attn.{in_proj_qkv,in_proj_z,out_proj}`** | R012 + D4 |
| target 寫法 | TA 的 regex 形式，限定 `model.layers.N.(self_attn|linear_attn|mlp)`，避免匹配到視覺模組 | TA `adapter_config.json` |
| lr／scheduler／warmup | 1e-4／cosine／0.03 | R012 |
| epochs | 1 | R012 |
| batch_tokens | 32,768（單筆約 19k → 需要梯度累積） | R012 |
| max_len | **28,672** | 決定 B |
| precision | BF16，gradient checkpointing | R012 |
| seed | 0 | R012 |
| loss | completion-only（`ChatTemplateTokenizer`） | R012 |
| thinking | off | R012 |

需要的程式修改：`ALLOWED_TARGETS` 加入三個 linear attention 模組；`MAX_LEN_CAP`；SFT 輸入改讀 R081 的樣本格式。

### 6.2 Gate 2（R082，G-C）[決定 B]
| 檢查 | 標準 | 不過 |
|---|---|---|
| trainable parameters | 與依 config 計算的理論值相同；報告各模組群參數數 | INVALID |
| adapter 結構 | tensor 涵蓋 8 層 attention、24 層 linear attention、32 層 MLP；無 vision／embed／lm_head；`adapter_check` 與官方 `check_submission` 無錯 | INVALID |
| 記憶體 | R081 中最長的 3 個樣本各跑 forward／backward **與 optimizer step**，峰值 < 23 GB | INVALID → 先研究不犧牲 context 的工程替代方案，**不自動降低 max_len** |
| 梯度累積 | ≥ 2 個 micro-batch 累積後一次 optimizer step；與單一 batch 的梯度一致（數值容差內） | INVALID |
| checkpoint | 存檔 → 重新載入 → 繼續 1 步：optimizer／scheduler／RNG 狀態還原，loss 與未中斷的對照相同（容差內） | INVALID |
| 訓練速度 | 20 步 smoke 的 token/s | 只記錄；**R082 後重估 R083–R086 成本並回報** |
| vLLM 載入 | vLLM 0.25.1、評分啟動指令載入成功 | INVALID |
| adapter 生效（確定性） | (a) HF：同一批輸入，LoRA 啟用 vs 停用的 logits 最大絕對差 > 0；(b) vLLM：temperature 0、回傳 logprobs，8 個 val prompt 的 target token logprob 與 base 不同；(c) HF 與 vLLM 的 LoRA logprob 在同一位置的 argmax token 一致（報告一致率與最大差） | INVALID |
| 推論相容 | 8 個 prompt 的 tool call 經 `qwen3_coder` 解析成功 8/8 | INVALID |

OOM 時優先研究的工程替代方案（需回報後執行）：batch 只放 1 筆、全層 gradient checkpointing、CE 分塊已啟用、activation offloading、fla kernel 設定。會改變訓練數值的方案（例如 8-bit optimizer）需另外核准。

### 6.3 R083 Pilot SFT
- 單次訓練，1 epoch，config 同 §6.1。
- **訓練內分段 gate：無**。理由：沒有便宜又敏感的既有機制指標可在訓練中途量測；val loss 不是既有指標；只有一次訓練。只記錄 train／val loss 作工程監控（發散、NaN → INVALID）。
- 只保留最後一個 checkpoint；不依 val 結果挑中間 checkpoint。

---

## 7. Evaluation Protocol（⛔ 待授權）

### 7.1 R084 離線評估
- **主評估**：val 的 120 個分層 context × {B0, L1} × k = 3，persona = B0：**720** 次。
- **persona 相容**：val 另取 40 個分層 context × {P-AB, P-AB′} × {B0, L1} × k = 2：**320** 次。
- **shortcut 探針 [決定 C]**：val 中符合「歷史曾對商品 X 嘗試購買而 `no_stock`；X 目前在 board 上有庫存、可負擔；X 是 evaluation oracle best 或並列 best」的 context，上限 40 × {B0, L1} × k = 3：**≤ 240** 次。量測買 X 的比例。不足 10 個時只報告數量。
- **R084 總生成數上限 1,280**。
- **取樣種子的配對定義（統一）**：seed = `_gen_seed(seed=0, cond, tid, k)`，其中 `cond` = **persona 條件名稱（B0、P-AB、P-AB′），不含 adapter**；因此 B0 與 L1 在同一（persona, context, k）使用相同種子。B0 與 L1 在同一 vLLM session 中以 LoRA 切換生成。
- 取樣設定與市場相同（temp 0.7、top_p 0.95、thinking off、max_tokens 8192）。

### 7.2 指標（沿用既有定義；新指標只描述）
| 指標 | 定義來源 | 用途 |
|---|---|---|
| V、D、R、R_excl_dup、W、N | §11.3（evaluation oracle） | G-E |
| D 的兩個成分：不在 `utility_of_next_unit`、qty > 1 | §11.3 的 D 拆開報告 | 描述 |
| stale-copy rate | §14.5 | 描述 |
| 8 類錯誤分類 | §11.6.5 | 描述 |
| input／output tokens | — | 描述 |

統計：
- **主要**：每個（條件、context）先平均 k 次，再以 context 為單位 bootstrap 2000 次，95% percentile CI。
- **敏感度分析 [決定 C]**：以 agent-trajectory（agent-market）為單位的 cluster bootstrap，報同樣的差與 CI；兩者結論不一致時明列。
- 列出所有比較，不做多重比較校正。

### 7.3 數量泛化（D3）
- **事實**：規格規定每位 buyer 只對每項商品的 1 個單位有價值（ITEMS.md、規格 p.31）[規格]；item list 建出的市場只有 1 格效用（`adlmarket/schema.py`：`utility=(buyer_value,)`）[程式]；評分的 3 個 economy 都是 item list（規格 p.24、FAQ）[規格]。
- **結論**：在規格允許的 item list 中無法產生多件仍有正效用的商品；依 D3 不擴張範圍。**本輪不驗證多件效用 economy 的泛化** [決定 C]。
- **登記的風險**：Shortcut learning。「永遠 qty = 1」在單件效用 economy 中代價預期很低；「歷史中出現過的商品就不買」代價較高（錯過缺貨後重新可買的商品），由 shortcut 探針描述。

### 7.4 Gate G-E（事前登記；沿用 R044 §11.4、R046 §14.6）
比較 = L1 − B0（persona B0，主評估 120 個 context，context-level bootstrap）。

**GO 需要全部成立，且沒有觸發人工審查：**
1. **D**：差的 95% CI 完全 < 0。
2. **V**：L1 的 V ≥ 0.80，且 V 差的 CI 不完全 < 0。
3. **W**：W 差的 CI 不完全 > 0。
4. **R**：差的 CI 不完全 > 0。
5. **R_excl_dup**：差的 CI 不完全 > 0。
6. **persona 相容**：P-AB、P-AB′ 各自的 L1 − B0 中，D 的 CI 不完全 > 0，且 V、W 通過同樣的檢查。

**Practical safety review [決定 C]**：V 點估計下降 > 3 個百分點，或 W 點估計上升 > 3 個百分點 → 回報並人工審查，**不自動 GO**（即使 1–6 全部成立）。

**解讀**：
- 「CI 不完全落在變差方向」只代表**沒有偵測到**顯著退步，**不代表已證明沒有退步** [決定 C]。
- GO 不代表 L1 有效；NO-GO 不代表 L1 無效（AGENTS.md #13）。

**NO-GO**：任一條不成立 → 不跑 R085；回報失敗的條件、錯誤分類、剩餘的失敗機制（D1）。
**INVALID**：生成基礎設施失敗 > 1%、prompt 重建不一致、adapter 未生效 → 修好重跑。

### 7.5 R085 市場驗證（描述性；分段 gate：無）
- **設定**：E4（seed 104）；Phase 2 buyer 市場；每市場 10 位 buyer：L1 × 3、B0 × 3、TA × 3（錨點）、TA × 1（補位）；`rotate: false`。
- **對稱席位交換 [決定 C]**：同一個市場配置跑 2 次；第 1 次 L1 坐席位組 S、B0 坐席位組 S′；第 2 次交換。席位計畫寫入 manifest（沿用 R045 的固定座位機制，於 ticket 06 確認規格允許）。
- **分段 gate：無**。理由：2 個市場的 surplus 是高雜訊指標（B0 複本 SD 約 $114 [資料]）。
- **底線**：L1 的 no_call ≤ 20%（M4 gate）。超過 → L1 不可提交。
- **追蹤**：no_stock rate、連續 no_stock 串長、successful purchase rate（D2）；qty > 1、M_dup、M_miss、stale-copy、W、output token、surplus、錨點分數。
- **讀法**：L1 vs B0 的席位交換配對差，逐次列出；不宣稱 surplus 效果。

### 7.6 R086 R045b 一次性評估
- **時機**：開發階段完全結束、最終候選 checkpoint 與 §7.1–7.2 的評估方法凍結（hash 登記）後；只讀一次 [決定 C]。
- **內容**：R045b 的 263 個 focal 決策（P-AB persona，自產歷史）× {B0, L1} × k = 2 = **1,052** 次生成；指標同 §7.2；比較同 §7.4 的 1–5 條，**只報告**。
- **不得**用於 checkpoint 選擇、persona 選擇、或任何後續優化。結果寫入 Research Wiki。

### 7.6a R086 預先登記（2026-12-16，工程準備；**未凍結、未授權讀取 R045b**）
程式：`adlresearch/l1heldout.py`；測試：`tests/test_l1heldout.py`（只用 synthetic 的 R045b 副本）。

**凍結（週六，使用者決定交付模型之後才做）**
- `python -m adlresearch.l1heldout freeze --adapter <dir> --label <名稱> --source-run <訓練 run> --decision "<交付決定>"` 寫出 `experiments/R086_freeze.json`，commit 並 push 後才可上實驗室。
- 凍結內容：
  - 候選 adapter 的目錄 hash 與 safetensors hash（程式裡沒有寫死任何候選）；
  - B0 identity LoRA 的目錄 hash、P-AB persona hash；
  - evaluator hash：8 個決定 R086 量什麼的程式檔（`l1heldout`、`l1eval`、`replay46`、`diag`、`diag_ctx`、`l1data`、`adlmarket/policies`、`adlmarket/prompts`），CRLF 正規化後計算；
  - 設計數字（263、k = 2、1,052、seed 0、生成參數、infra 門檻）；
  - 交付決定原文；
  - 承諾原文：「R086 的結果只報告，不參與 checkpoint 選擇、persona 選擇、交付決定或任何後續優化」。
- 凍結檔只寫一次。R086 讀過 R045b 之後就不能再取代。
- 開跑前可用 `verify`（不讀 R045b）確認凍結檔與目前的程式碼和 adapter 一致。

**讀 R045b 之前必須全部通過（任一不過就拒絕，R045b 不會被開啟）**
1. 凍結檔存在、格式正確。
2. evaluator hash、候選 adapter hash、B0 hash、P-AB hash、設計數字都等於凍結值；不一致時列出哪個檔案改了。
3. 一次性規則（見下）允許。
4. `--vllm-cmd` 有填、預算 gate（`lab_caps.yaml` 的 L1 上限）通過。
5. 兩個 LoRA 都已由 vLLM 載入。

**讀取收據**：開啟 R045b 之前先寫 `runs/R086/heldout_access.json`。收據記錄每次開啟的時間、freeze hash、git commit 和每次 resume。

**資料定義**
- focal 決策 = R045b 中 `B0_*` 座位、錄下結果為 `accepted` 的 buyer 回合，也就是 R046 `load_sources` 的規則。同一規則在 R045a 上得到計畫記載的 270 筆，已在測試中確認。
- persona 用 P-AB，也就是 R045b focal 座位實際用的 persona。限制：這不是交付用的 persona_1。

**判讀**
- 指標、bootstrap（context 2000 次為主，agent-market cluster 為敏感度分析）與 R084 相同。
- 比較列出 §7.4 第 1–5 條「成立／不成立」和 practical safety 門檻，**不作 GO／NO-GO**。
- 報告格式見 `summary_markdown`：
  1. 承諾與交付決定；
  2. 工程檢查；
  3. 各條件指標；
  4. 候選 − B0 的差與 CI；
  5. 第 1–5 條描述；
  6. 8 類錯誤分類；
  7. 解讀限制。

**恢復規則**（同一個 freeze hash 視為同一次評估）
| 情況 | 處理 |
|---|---|
| 中斷、當機、vLLM 掛掉、預算用完 | `run --resume`，freeze 不能變。已完成的生成保留；最後一行若寫到一半就丟掉重生；infra 失敗用相同 seed 最多重試 2 次。 |
| 檔案中間有壞行 | 判定為損毀並停止，回報使用者。 |
| focal 數 ≠ 263，或錄下的 prompt 不是 P-AB | 不生成任何一筆就停止（INVALID），回報使用者。 |
| 跑完後工程檢查未過（重試後 infra > 1%、adapter 未生效或未載入、生成不完整） | **指標不計算、不顯示**。修好後用 `run --reissue` 重來一次，只允許評估同一個候選 adapter。 |
| 指標已經報告 | 評估結束，之後任何 run 都拒絕。 |

- 預估：1,052 次 × R084 速率（1.266 GPU-h／1,160 次，含 vLLM 啟動）≈ **1.15 GPU-h**；宣告值在凍結時決定。
- 分段 gate：無。理由：< 2 GPU-h，而且只報告。

---

### 7.7 R088 搶購感知的重新標籤 SFT（2026-12-17 使用者批准；L1 上限改為 25.0）
依據：`refine-logs/L1_PRE_FREEZE_PRIORITIES.md` §1（缺貨根因）、§3（設計）；R087 的缺貨分類（L1 的 no_stock 100/100 是同 tick 搶購）。以下在看到任何 R088 結果之前登記。

- **Hypothesis H-L1c**：把訓練標籤從「oracle best」改成「最佳 listing 在看板上 in_stock ≤ 1 時，改選不會被搶的最佳 qty-1 候選」，可以降低搶購造成的 no_stock、增加成功購買數，而且不回退 D、V、W。
- **Baseline**：R083（目前的 Champion）與 B0（identity + persona_1）。
- **Variables**：只改標籤規則（`l1data --label-rule avoid_contested`，資料集 R088D）。
  - 「不會被搶」＝ in_stock > 1 的 listing，或給自己的 offer（offer 只給這個 buyer，別人搶不到）。
  - 沒有正 net 的替代 → 維持 R081 標籤。
  - 其餘全部與 R083 相同：同一批 sample id、prompt、persona 分配、切分（Q10 檢查）；同一個 config（`sft_l1_offload.json`）、步數、seed。
- **資料集事實**（CPU，2026-12-17，不是結果）：
  - train 882 筆中 269 筆 contested，268 筆改標，1 筆沒有替代；val 297 筆中 85 筆 contested，84 筆改標。
  - 改標平均放棄 $8.09（train）的 label net。
  - 舊規則重建與 R081 逐筆相同。
- **Metrics**：
  - 離線：D、V、W、R、R_excl_dup（§7.2 定義）。
  - 新指標，只描述：contested context 中「選了不會被搶的候選」的比例（R088 對 R083）。
  - 市場：no_stock 率、搶購數、成功購買數、surplus（§7.5、R087 的定義）。
- **Compute**（L1 上限 25.0，已用 10.227）：

  | 段 | run | 估計 | 宣告 |
  |---|---|---|---|
  | 訓練 | R088 | ≈ 3.3（R083 實測 3.24，token 數相同） | 3.6 |
  | 離線 G-1 | R089 | ≈ 1.0–1.2（120 個 context × k=3 × 3 個 adapter = 1,080 次生成） | 2.0 |
  | 市場 G-2 | R088a–f | ≈ 4.2（E4、E5、E6 × 席位交換 = 6 個市場） | 6 × 1.0 |
  | 合計 | | ≈ 8.7 | 11.6 → 已用＋宣告 21.8 ≤ 25.0 |

- **分段 gate：有**。理由：前段（訓練）產出的 adapter 後段直接使用；G-E 是便宜又敏感的既有機制指標。門檻沿用 §7.4，不另設新門檻。
  - **G-1（離線，R089；run id 規則不允許 R088E，2026-12-17 改名，設計不變）**：R088 − B0 的 G-E 第 1–5 條全部成立，而且 R088 的 V 點估計不比 R083（同一次 run）低超過 3 個百分點（§7.4 practical safety 門檻）。
    - 不跑 persona 相容（第 6 條）與 shortcut 探針。理由：R088 只改了標籤，prompt 與 persona 分配都和 R083 相同（Q10）。
    - GO → 跑 G-2 市場。
    - NO-GO → 停止，R083 維持 Champion；回報失敗的條件。
    - INVALID（生成 infra 失敗 > 1%、adapter 未生效、prompt 重建不一致）→ 修好後重跑。
  - **G-2（市場，R088a–f）**：只描述，**不設 surplus 門檻**（高雜訊）。
    - 設計和 R085a/b、R087a–d 完全相同，只把 L1 席位的 adapter 從 R083 換成 R088。
    - 跟 R083 在同一個 config 的結果逐 run 比較：no_stock 率、搶購數、成功購買數、席位平衡 surplus 差。
    - 底線同 R085：R088 no_call ≤ 20%。
  - GO 不代表 R088 有效；NO-GO 不代表無效（AGENTS.md #13）。
- **凍結決策**：週六由使用者根據 G-1、G-2 決定是否以 R088 取代 R083；趕不上 → 維持 R083。
- **風險**：
  - 30% 的訓練標籤改變，可能拉低 D、V 以外的行為（例如更常選次佳）。
  - 3 個 R088 複本在同一市場可能互搶次佳。
  - 規則是我們設計的啟發式，不是最佳策略。

### 7.8 R091–R094 收尾行為修正：DAgger 式補資料（2026-12-17 登記；使用者 2026-12-17 核准寫程式、E7、L1 上限 33.0）
依據：§14.4「R088 損失拆解」。以下在任何 R091–R094 結果產生之前登記。

**失敗行為（已驗證的事實，CPU）**
- 看板上已經沒有正 surplus 選項的收尾情境（扣掉第一回合）：R088 38 次中只 wait 1 次，買效用 0 的商品 34 次、需要但不划算的 3 次，每個 L1 buyer 平均損失 $15.9。R083 只遇到 4 次，全部 wait（樣本太少，不能說 R083 沒有這個問題）。
- 訓練資料不是標籤錯誤：R081／R088D 的 24 筆 wait 大多是第一回合空看板，只有 4 筆是收尾情境；可訓練來源（R011、R045a e0／e1、R010）都幾乎沒有收尾範例。所以單純加權 wait 教不到這個行為（已排除）。

**方法：DAgger（Ross et al., 2011）一輪**
- 原理：模型只看過別人的軌跡，遇到自己才會走到的狀態（例如買得順、提早把需要的商品買光）就沒有範例。讓目前的模型（R088）實際去玩，收集它走到的情境，用既有的標籤規則補上正確動作，再加進訓練資料訓練一次。
- 只做一輪，不迭代。

- **Hypothesis H-L1d**：把 R088 在新 economy 中自己走到的情境（以 `avoid_contested` 規則標籤，收尾情境的標籤即為 wait）加進 R088D 再訓練，可以讓收尾情境的 D（買效用 0 的商品）下降，而且 G-E 第 1–5 條對 B0 不回退。
- **Baseline**：R088（父模型）、B0；R083 只作收尾指標的對照。
- **Variables**：只多了訓練資料。R088D 的 882 筆（train）原封不動；新增 R091a–d 中 R088 agent 的情境；val 不變（R045a e2_m0，297 筆）。config、seed、標籤規則與 R088 相同；步數隨 token 數增加（1 epoch）。

**新 economy E7（需使用者同意）**
- itemgen seed 107，依 ITEMS.md 規則產生，登記 hash，`holdout: false`。
- **只用於產生訓練資料**，不用於任何評估或選擇。E4–E6 維持只做評估；E2、E3、H1–H3 維持保留；R045b 不碰。

**各段**
| 段 | run | 內容 | 估計 GPU-h | 宣告 |
|---|---|---|---|---|
| 收資料 | R091a–d | E7，4 個市場（seed 0–3），配置同 R088a（R088 × 3、B0 × 3、TA）；只收 R088 agent 的情境 | ≈ 2.8 | 4 × 1.0 |
| 資料集 | R092 | R088D train ＋ R091a–d 的 R088 情境（≈ 4 × 3 × 30 = 360 筆）；G-B 全部檢查 ＋ Q10（R088D 的列原封不動） | CPU | — |
| 訓練 | R093 | `sft_run --mode dagger`，資料 R092；估計 ≈ 517 步 | ≈ 4.6 | 5.0 |
| 離線 G-1 | R094 | 主評估：R084 的 120 個 context × k=3 × {B0, R088, R093}；收尾集：R085／R087／R088 市場紀錄中扣掉第一回合、training-label oracle 沒有正候選（標籤 = wait）的情境 **108 個** × k=3 × {R083, R088, R093}；共 2,052 次生成 | ≈ 2.2 | 3.0 |
| 小型市場 G-2 | R093a、R093b | E6 席位交換一對，配置同 R088e／f（R088 在 E6 收尾浪費最多），L1 席位換成 R093 | ≈ 1.4 | 2 × 1.0 |
| 合計 | | | ≈ 10.9 | 14.0；已用 18.651 ＋ 14.0 = 32.651 ≤ 33.0 |

- 收尾集只拿 E4–E6 的市場紀錄做**評估**，不進訓練資料。它會變成開發用的評估集；最終公正評估仍只靠 R086（R045b）。
- **L1 上限 33.0**（使用者 2026-12-17 同意；`lab_caps.yaml` 由使用者修改）。完整 6 場市場與 R086 另外計算。
- 收尾集數量的修正（寫程式時，任何結果之前）：原登記寫「≈ 72 個」是用名目 surplus 粗算；實作改用與訓練標籤一致的 training-label oracle（考慮低品質商品的期望價值），12 個 run 共 108 個（R085a 0、R085b 7、R087a 4、R087b 5、R087c 7、R087d 5、R088a 8、R088b 16、R088c 1、R088d 12、R088e 15、R088f 28）。生成數與預算隨之更新。

**分段 gate：有**。理由：每段產出都被下一段直接使用；收尾 D 與 G-E 都是便宜、敏感的既有指標。門檻沿用 §5.2 與 §7.4，不另設新門檻。
- **G-0（資料，R092）**：G-B 全部 PASS（Q1–Q8、Q10），且新增資料中收尾情境的 wait 標籤 ≥ 20（沿用 Q9 的 wait ≥ 20）。
  - 不足 → **STOP 回報**，不自動多跑市場；是否加跑由使用者決定。
- **G-1（離線，R094）**：
  - GO 需要全部成立：R093 − B0 的 G-E 第 1–5 條；R093 的 V 點估計不比 R088 低超過 3 個百分點（§7.4 practical safety）；收尾集上 R093 − R088 的 **D_gen** 差 95% CI 完全 < 0（沿用 G-E 第 1 條的形式）。
  - **修訂（2026-12-17，寫程式時發現，任何結果之前；使用者 2026-12-17 同意）**：既有的 D（§11.3）分母是購買次數，模型在收尾時完全 wait（修正想達到的行為）D 就沒有定義，規則會誤判 NO-GO。收尾集改用 D_gen = 錯誤購買（不在效用表或 qty > 1，同 D 的分子）÷ 全部生成；門檻形式不變。原本的 D 保留為描述。
  - GO → 跑 G-2。NO-GO → 停止，回報失敗條件；R088／R083 維持候選。
  - INVALID：生成 infra 失敗 > 1%、adapter 未生效、prompt 重建不一致（收尾集另檢查重建 prompt 的訊息數與 token 數 = 紀錄，需要 tokenizer）；或收尾集上 R088 的 D_gen 95% CI 不完全 > 0（離線重現不出市場看到的失敗，這個指標就量不到改善）→ 修好或回報，由使用者決定。
- **G-2（小型市場）**：只描述，不設 surplus 門檻。底線同 R085：R093 no_call ≤ 20%。和 R088e／f 逐 run 比較收尾情境的 wait 比例、買效用 0 的次數、no_stock 率、surplus。
- GO 不代表 R093 有效；NO-GO 不代表無效（AGENTS.md #13）。
- 完整 6 場市場只給最後的凍結候選，另外登記。

**描述性指標**：收尾集上三個 adapter 的 wait 比例；收尾集的 R（是否因此錯過正 surplus 選項）；R092 的類別分布（新增資料中 contested、收尾、第一回合的數量）。

**風險**
- E7 的商品分布和 E1 不同，可能改變其他行為；由 G-E 與 G-2 把關。
- 收資料市場裡 3 個 R088 複本互搶，情境分布會比正式評分更擁擠。
- 新增的 360 筆中，收尾情境只占約 25 筆，可能仍然教不夠；G-1 的收尾 D 會直接量到。
- 只做一輪 DAgger，R093 可能又走到新的、沒看過的狀態。


#### 7.8 結果（2026-12-18／19；GO／NO-GO 只決定是否繼續，不是研究結論）

- **R091a–d**（E7 收資料）：4 場完成，2.365 GPU-h。
- **R092**：G-B PASS；新增 360 筆（全部來自 R088 席位，與登記相同）；G-0 收尾 wait 標籤 67（下限 20；各 run 14／18／19／16）；Q10 R088D 原封不動；train 的 wait 標籤 24 → 103。
- **R093**：512 步（估計 ≈ 517）、4.431 GPU-h；無 NaN；val loss 0.196 → 0.0086；adapter_check ok；safetensors `1bf88248…1e94` 與 manifest 一致；目錄 hash `a2a64764…418b` 釘入 `l1market.R093_ADAPTER_SHA256`，`make-r093` 產生 R093a／b（與 R088e／f 只差 adapter 與 run id；座位計畫相同）。
- **R094：G-1 GO**，2.078 GPU-h，2,052 筆，工程檢查全過（收尾集 precheck 訊息數與 token 數 = 紀錄）。
  - 主評估（120 個 context）：R093 − B0 的 D −0.286 [−0.365, −0.212]、V +0.114 [0.069, 0.158]，G-E 1–5 全過；R093 − R088 各指標 CI 都包含 0（R −0.46 [−1.21, 0.16]），沒有偵測到主評估上的退步。
  - 收尾集（108 個 context）D_gen：R083 0.130、R088 0.395 [0.324, 0.469]（CI 完全 > 0，離線重現了失敗）、R093 0.000 [0, 0]；R093 − R088 −0.395 [−0.463, −0.324]（agent cluster [−0.502, −0.294]）。wait 比例 R083 0.491、R088 0.151、R093 0.790。
  - 已驗證：R093 在錄下的收尾情境中不再買效用 0 的商品，主評估上與 R088 沒有可偵測的差異。可能解釋：新增的 79 筆 R088 自己情境的 wait 標籤直接覆蓋了這類狀態。未回答：（1）市場中模型自己走到的收尾是否同樣改善（離線歷史是別人的軌跡）；（2）R093 會不會在該買時也過度 wait（主評估 W 差 0，但收尾集以外的 wait 傾向只在市場量得到）；（3）收尾集約四成來自 R088 的市場、R092 的新資料也來自 R088 在 E7 的軌跡，兩者同一個策略產生，離線改善可能高估。
- 帳本：18.651 + 2.365 + 4.431 + 2.078 = 27.525／33.0；R093a／b 宣告 2 × 1.0 → 29.525。
- **R093a／b**（E6 席位交換，描述，2026-12-20）：底線通過（no_call 0／180），工程 9／9，1.421 GPU-h；帳本 28.946／33.0。
  - 市場中的收尾行為（R093；同配置的 R088）：R093a 收尾 5 回合、wait 5、買效用 0 為 0（R088e 10／0／8）；R093b 2／2／0（R088f 17／0／10）。離線看到的修正在模型自己走到的收尾也成立（2 個 run，次數少）。
  - 其他（跨 run，單一配置，雜訊 SD ≈ 40）：surplus 平均 140.9／109.6、137.2／134.1；no_stock 率 0.195／0.230、0.286／0.184（R093b 較差）；不在效用表的購買 0、qty>1 0。席位平衡 L1−B0：R093 +215.9、R088 +206.6。
  - 未回答：surplus 是否真的提高（n = 2，無法區分雜訊）；其他 economy（E4、E5）的行為；R093b no_stock 較高是否只是隨機。

## 8. GPU Budget（3090；硬上限 10.0 GPU-h，含失敗 session）[決定 6]

| Run | 內容 | 依據 | 估計 |
|---|---|---|---|
| R080、R081 | CPU | — | 0 |
| R082 | Gate 2 | R012 0.58 h | 0.5 |
| R083 | ~900 筆 × ~19k token | R012 1,600 tok/s × 0.85 [估] | 3.5 |
| R084 | ≤ 1,280 次生成 | R046 2,460 次 2.75 h | 1.5 |
| R085 | 2 個市場 + 啟動 | R045 約 50 分／市場 | 1.8 |
| R086 | 1,052 次生成 | 同 R084 | 1.2 |
| **合計** | | | **8.5** |
| 預備 | | | 1.5 |

- R081 完成後以實際 token 數重估 R083；R082 完成後以實測速度重估 R083–R086。
- 預備 1.5 h 只能用於已登記 run 的 INVALID 重跑。不得投入其他訓練方向。
- `experiments/lab_caps.yaml` 的 `L1: 10.0` 由使用者親自修改 [決定 6]。
- AGENTS.md #12 的 Colab 例外：**僅限本里程碑**的實驗室 3090 [決定 6]。
- 累計達 9.0 h 時停下回報。每個 run 打包 `adl_return_r08x*.tar.gz` 並複製到實驗室桌面（AGENTS.md #14）。

---

## 9. Failure Branches

| 情況 | 判定 | 下一步 |
|---|---|---|
| G-A 重大矛盾 | STOP | 回報；候選修正為「缺貨感知標籤」，需另行登記與核准 |
| G-A：A1 CI 含 0 | 繼續 | 明列；R085 以機制指標為主 |
| G-B Q1–Q8 不過 | INVALID | 修程式後重跑 R081 |
| G-B Q9 不足 | STOP | 回報；**不得用 E4 補資料** |
| G-C 記憶體 OOM | INVALID | 研究工程替代方案並回報；不自動降 max_len |
| G-C 其他 | INVALID | 修好重跑 |
| R083 發散／NaN | INVALID | 回報；不自動調 lr |
| G-E NO-GO | NO-GO | 回報失敗條件與剩餘失敗機制；不自動第二次訓練 |
| G-E 人工審查（V −3 pp／W +3 pp） | 審查 | 回報，由使用者決定 |
| R085 no_call > 20% | 不可提交 | 回報 |
| 預算達 9.0 h | 停止 | 回報 |
| 12/19 前未完成（2026-12-16 使用者由 12/16 延後） | — | 12/20 起只做交付；buyer adapter 由使用者在 L1 與 identity（B0）之間選 |

**後援**：交付的 buyer adapter 預設為 identity（B0），除非 L1 通過 G-E、R085 底線且使用者選擇 L1。

---

## 10. Reproducibility Requirements [決定 7、審查 D]

兩種重現要分開：

| 層級 | 內容 | 能否在乾淨目錄完成 |
|---|---|---|
| **(1) 從已交付的 dataset 重現訓練** | `training/data/l1_train.jsonl.gz`（壓縮後放入 submission ZIP）＋ `training/train.sh` → adapter | **能**（需要 GPU 與 `download.sh` 取得 base model） |
| **(2) 從原始 market events 重建 dataset** | R081 的 CLI 讀 `runs/R011`、`runs/R045a` 的 events | **不能**：原始 events 不在 ZIP 中；README 只說明程式與輸入 hash，**不宣稱**可在乾淨目錄完整重跑 R081 |

要求：
1. 每個 run 寫 manifest（git commit、dirty flag、輸入／輸出 hash、套件版本、GPU-h、指令）。
2. dataset 的 sha256 寫入 manifest 與 `training/README.md`；`train.sh` 開始前驗證 hash。
3. **大小檢查**：官方 `check_submission.py` 對單一檔案 > 1.5 GB 報錯 [程式 `scripts/check_submission.py:261`]；R081 報告壓縮後大小，交付前再跑一次 checker。不公開上傳 HF [決定 7]。
4. 環境：套件版本（torch、transformers、peft、fla、causal-conv1d）、硬體 RTX 3090 24 GB、訓練時間寫入 README。
5. README 必填項（規格 p.56）：thinking off、buyer checkpoint 是 L1 或 identity、seller 是 identity、persona 的寫法。
6. 12/17–12/19 只做交付與重現性檢查。

---

## 11. 已驗證／假說／估計／尚未回答

**已驗證的事實**
- 可用 context：R011 + R045a 共 1,195 個、40 個 agent-market、4 個市場（盤點）。
- context 長度 p50 約 17–19k、最大 27,128 token；現行 max_len 16,384 會丟掉約 2/3。
- `ChatTemplateTokenizer` 只對 target completion 計 loss [程式]；R081 Q5 逐筆驗證。
- 規格與程式都只給 item list 單件效用。
- TA adapter 涵蓋 linear attention 三個模組，由同一 vLLM 服務 [程式]。
- R046 結果已在本機獨立重算，與實驗室一致。

**研究假說**：H-L1、H-L1b、H-L1c（§1）。

**成本估計**：§8 全部是 [估]；最大不確定是長 context 的訓練速度與記憶體（R082）。

**尚未回答**：oracle regret 與 surplus 的關係（R080）；28k token 在 3090 上能否訓練（R082）；無 content 的 target 對 V 的影響（R084）；wait 樣本偏少是否造成 W 問題（R084）；對新 economy 的泛化（R085，只能描述）。

---

## 12. 待決事項

（v1 的 7 項已全部由使用者決定，見 §13。）

---

## 13. 審查決策與變更紀錄

### 13.1 使用者審查（2026-12-12）：Conditional GO
維持 L1 主線；不開新研究、不擴張至 L6、DPO、DAgger、seller training。

**Approved Decisions**
1. G-A 第 2 條（oracle-best `no_stock` > 0.5 且 CI 下界 > 0.5 → STOP）接受，解讀為觀察性風險訊號，不是因果證據；A1 另報各市場、B0／TA 分組描述。
2. target 為純 tool call，無 reasoning content、無 `private_state`。
3. persona 在 B0、P-AB、P-AB′ 之間分層確定性輪替；不複製 context。
4. Q9 下限 bulk ≥ 50、stale ≥ 100、wait ≥ 20。
5. E4（seed 104）只用於 R085；E2、E3、H1–H3 保留。
6. L1 硬上限 10 GPU-h；AGENTS.md #12 例外僅限本里程碑；`lab_caps.yaml` 由使用者修改。
7. dataset 壓縮後放入 submission ZIP；不公開上傳 HF。

**Required Revisions**（A：資料與 oracle；B：工程；C：評估；D：重現性）已併入 §4.2、§5.1–5.2、§6.2、§7.1–7.6、§10。

**Execution Authorization**：只授權 R080、R081。G-A、G-B 通過後回報完整結果、資料集分布、實際 token 數、資料品質、更新後的 GPU 成本，取得授權後才可啟動 R082 或任何 GPU 運算。不得讀取 R045b；不得啟動其他訓練方向；不得突破 10 GPU-h。

### 13.3 使用者決定：Q9 不足（2026-12-12）
R081 build 的 train bulk = 36 < 50。使用者選 **(a)**：維持事前登記的切分（val = R045a `e2_m0`），不改切分、不補資料，把 bulk 36 筆登記為限制。
- 限制內容：train 的 bulk 樣本只來自 2 個 agent-market（R011 `B0_r3` 占 78%）；val 的 77 個 bulk 案例大多來自 train 沒見過的軌跡。
- 解讀影響：R084 在 bulk 子集上的結果是「少量訓練樣本下的泛化」，不是充分訓練後的效果；結果報告須註明。
- G-B 不再因 Q9 判 STOP；其餘檢查（Q1、Q1b、Q2、Q3 rendered、Q5、Q6）仍須通過。程式以 `--accept-q9` 記錄此決定於 `quality.json`。

### 13.2 變更紀錄
| 版本 | 日期 | 變更 |
|---|---|---|
| v1 | 2026-12-12 | 草案 |
| v2 | 2026-12-12 | 併入審查：兩個 oracle 分開（§4.2）、A1 分組描述、G-A 第 2 條的解讀；Q1b、Q4a–c、分布與 agent-market 集中度報告；E4 不得補訓練資料；Gate 2 新增 optimizer step、梯度累積、checkpoint 重載、確定性生效檢查、R082 後重估成本、OOM 不自動降 max_len；practical safety review（±3 pp）；agent-trajectory bootstrap 敏感度分析；shortcut 探針改為 no_stock 後重新可買的 oracle best；H-L1b 範圍縮小；種子配對定義統一；R084 生成上限 1,280；R085 席位交換；R086 時機；重現性兩層分開與大小檢查；授權範圍限 R080、R081 |

---

## 14. 執行紀錄

| 日期 | Run | 結果 | 位置 |
|---|---|---|---|
| 2026-12-12 | R080 | G-A **CONTINUE**：A1 ρ = −0.647 [−0.825, −0.361]；A3 oracle-best no_stock 0.440 [0.385, 0.495]（未達 STOP，記為風險訊號） | `runs/R080/audit.md` |
| 2026-12-12 | R081 build | G-B **STOP（Q9）**：train bulk 36 < 50；其餘 CPU 檢查通過；tokenizer 檢查未執行 | `runs/R081/quality.md` |
| 2026-12-12 | R081 build（重跑） | 使用者選 (a)（§13.3）；G-B **PENDING**：等 tokenizer 檢查。資料集 hash 不變 | `runs/R081/quality.md` |
| 2026-12-12 | R081 tokcheck | 第一次 **INVALID**（Q1：5 個 context 重建 token 數不符）。原因：事件紀錄把 `raw_arguments` 截在 500 字元，R011 `ta_buyer_p2` tick 25–29 寫的 `private_state` 無法還原，tick 26–30 的歷史因此少了這段文字。全部資料只有這 5 個 turn 被截斷。修正：新增與結果無關的資料完整性排除規則（歷史視窗內含被截斷的 `raw_arguments` → 無法驗證、排除），排除 5 個 context | `adlresearch/l1data.py` `truncated_in_window` |
| 2026-12-12 | R081 build＋tokcheck（重跑） | G-B **PASS**（Q9 列為限制）。Q1 1,179／1,179；Q1b、Q2、Q3、Q4a–b、Q5、Q6、Q8 全部通過。train 882 筆、14.87M token；val 297 筆、5.10M token | `runs/R081/quality.md` |

### 14.1 GPU 成本重估（R081 實際 token 數；R082 實測後再更新）

| Run | 依據 | 估計 |
|---|---|---|
| R082 | 不變 | 0.5 |
| R083 | train 14.87M token ÷（R012 1,600 tok/s × 0.85 長 context 折扣）≈ 3.0 h；val loss 監控用 val 的 60 筆固定子集（約 1.1M token、只做 forward），在 step 0、中點、最後一步共 3 次 ≈ 0.2 h（2026-12-12 修正：原寫 0.1 h 只算了 1 次） | **3.2**（原 3.5） |
| R084 | 不變（≤ 1,280 次生成） | 1.5 |
| R085 | 不變 | 1.8 |
| R086 | 不變 | 1.2 |
| 合計 | | **8.2**（原 8.5；硬上限 10.0） |

最大的不確定仍是 28k token 下的實際訓練速度與記憶體，要等 R082 量測。

### 14.2 R082 結果（2026-12-13）

- **已驗證：** Gate 2 判定 PASS（G1–G11），實際 1.219 GPU-h（計畫 0.5）。L1 已用 1.219 / 10.0。
- **已驗證：** smoke step 1–14 約 1,400 tok/s；step 15 起峰值 22.17 GiB、約 80 tok/s 且不回升。G3 的 reserved 24.20–24.47 GiB 超過實體 24.0 GiB。
- **可能的解釋：** WSL 的 CUDA sysmem fallback（顯存不足時退到系統記憶體而非 OOM）；allocator 碎片使其提早發生。
- **估計：** 以 1,400 tok/s 計，R083 ≈ 3.15 GPU-h；總計 1.22 + 3.15 + 1.5 + 1.8 + 1.2 ≈ 8.9 GPU-h（停止線 9.0，餘裕很小）。以實測平均 261 tok/s 計為 21.8，超過上限。
- **尚未回答：** 修正後吞吐能否穩定維持在約 1,400 tok/s；R083 能否在 9.0 停止線內完成。R083 暫停，待使用者決定處理方式。

### 14.3 R082b 結果（2026-12-13）

commit `e1e3bf6`（`expandable_segments`、吞吐守門、G3 reserved 檢查），`--scope hf1`，實際 0.219 GPU-h。L1 已用 1.219 + 0.219 = 1.438 / 10.0。

- **已驗證：** 判定 **INVALID**：G1、G4、G6、G7 PASS，G3 INVALID。
- **已驗證（吞吐修好）：** smoke 20 步全在 1,347–1,433 tok/s，平均 1,402，守門沒有觸發。step 15 和 R082 崩掉的是同一批，峰值 22.167 GiB，這次 1,347 tok/s，下一步回到 1,415。
- **已驗證（G3）：** 最長 3 筆（val，27,399–27,578 token）peak allocated 22.13–22.35 GiB，reserved 22.90–22.96 GiB，比 R082 的 24.20–24.47 少約 1.5 GiB。G3 開始時量到：card 24.0、free 14.611、本 process 已 reserved 8.088，所以 budget 22.699 GiB；reserved 22.957 超過 budget 0.258 GiB，超過 budget − 0.25 共 0.508 GiB。這個 process 的 torch allocator 以外佔用 24.0 − 22.699 = 1.30 GiB（CUDA context、桌面顯示、其他 process；未拆分量測）。
- **已驗證（重估）：** R083 3.129 GPU-h（14,872,883 ÷ 1,402 tok/s = 2.95 h，加 val forward 0.18 h）；L1 合計（以計畫值計 R082 0.5）8.129。以實際已用重算：1.438 + 3.129 + 1.5 + 1.8 + 1.2 = 9.07 GPU-h，超過 9.0 停止線 0.07。
- **已驗證（gate 建議清單有一項無效）：** 「調整 ce_chunk」在 L1 沒有作用：每筆只有一個 assistant 決策當 target（G4 兩筆共 28 個 target token），遠小於 ce_chunk 1024，peak 來自 27k context 的 backbone activation，不是 lm_head。
- **已驗證（長度）：** train 最長 27,272 token（≥ 27,000 有 3 筆），val 最長 27,578。G3 挑的 3 筆都是 val；R083 對 val 只做 forward（不 backward），所以 G3 用 val 做 backward 比 R083 實際需要多約 1%（線性估計約 0.2 GiB，未量測）。
- **可能的解釋：** reserved 超過 budget 卻沒 OOM，表示多出的 0.26 GiB 可能落到系統記憶體（sysmem fallback 仍開著），或 G3 開始後桌面釋放了顯存。G3 沒有量速度，分不出是哪一種。
- **尚未回答：** NVIDIA「CUDA - Sysmem Fallback Policy」是否已設為 Prefer No Sysmem Fallback；那 1.30 GiB 的組成（桌面顯示佔多少）；R083 是否需要 G3 原門檻那 0.25 GiB 的餘裕。R083 仍暫停，處理方式待使用者決定；G3 門檻是事先登記的，不在看到結果後放寬。

### 14.4 記憶體工程 E0／E1（2026-12-13～15）

使用者決定讓程式在固定的 22 GiB PyTorch 記憶體預算下運作，G3 門檻不變。

- 研究：`refine-logs/L1_MEMORY_ENGINEERING_RESEARCH.md`。
- E0（CPU 實作與數值一致性）：`refine-logs/L1_MEMORY_E0_REPORT.md` §1–§7。
- E1（R082m）：前兩次執行是工程錯誤（§8–§9），第三次完成並選定 **activation offload**：
  - reserved 22.39 → 18.62 GiB；
  - 吞吐為 baseline 的 95.9%；
  - 數值差在 GPU 本身不確定性的 2 倍以內。
- R082m 合計 0.103 GPU-h；L1 已用 1.541。
- 重估：R083 ≈ 3.26、L1 合計 ≈ 9.55 GPU-h，超過原 9.0 停止線，停止線要由使用者重新設定。
- 下一步：R082c（offload 設定下的 hf1 recheck），待批准。
- 2026-12-16 **R082c PASS**（offload 設定，0.230 GPU-h）：
  - G3 reserved 19.15 GiB ≤ 22.449；G6 1,347.6 tok/s（R082b 的 96.2%）。
  - L1 已用 1.772。
  - R083 重估 3.254 GPU-h，L1 合計 9.53，超過 9.0 停止線，停止線與上限要由使用者重新設定。
  - 見 E0 報告 §11。
- 2026-12-16 **使用者批准 R083**，L1 上限 10.0 → **12.0**（`lab_caps.yaml` 由使用者在實驗室修改）。
  - R083 使用 offload 設定（`--l1-config offload`），宣告 3.6 GPU-h（重估 3.254 加約 10% 餘裕）。
  - 訓練中不設分段 gate（§6.3）。
  - 計畫 §8 的停止線原本是「10.0 上限、9.0 停下回報」。新上限下的停止線還沒有決定，要在 R084 開始前由使用者確認；R083 結束後 L1 約 5.0 GPU-h，不會碰到停止線。

- 2026-12-16 **R083 完成**：commit `5e64070`，offload 設定，實際 **3.238 GPU-h**（宣告 3.6；重估 3.254）。L1 已用 **5.010 / 12.0**。
  - 已驗證：
    - 367 步、14,872,883 token，單一 session，沒有中斷或續跑；
    - loss 和 grad_norm 沒有出現 NaN 或 inf；
    - tok/s 中位數 1,355.8（範圍 1,196.9–1,419.7），只有 1 步低於 1,200（step 15）；
    - peak 18.43 GiB；
    - offload 全部使用 pinned memory，`pin_fallbacks` 0；
    - adapter_check 和官方 `check_lora` 都沒有錯誤（400 個 tensor、rank 16、122 MB）。
  - val loss（60 筆固定子集）：0.1792（step 0）→ 0.0130（183）→ **0.0079**（367），下降約 96%。
  - train loss 各區段平均：0.074（1–20 步）→ 0.023 → 0.015 → 0.010 → 0.0058 → 0.0036（276–367 步）。
  - grad_norm 中位數 1.26 → 0.08；中段有尖峰（最大 17.4，在 50–100 步之間），已被 clip 1.0 限制，之後沒有發散。
  - 可能的解釋：target 是格式固定的行動，大部分 token 很容易預測，所以 loss 的絕對值很低。這只說明模型學會了 target 的分布，**不代表**行為變好。
  - 尚未回答：行為指標（V、D、R、W、N）要等 R084 離線評估。R084 開始前，要由使用者決定新上限下的停止線並批准。
- 2026-12-16 使用者把 §9 的截止日由 12/16 **延後到 12/19**（原定 12/17 起只做交付，改為 12/20 起）。理由：R083 剛完成，沒有任何行為證據可以在 L1 與 identity 之間選擇。R085、R086 是否在截止前執行，尚未決定。
- 2026-12-16 **使用者批准 R084**（`adlresearch/l1eval.py`，宣告 2.0 GPU-h，1,160 次生成）。
  - 計畫沒寫明、由實作決定的 6 點已經使用者同意，見 ticket 05：
    - 比例分層；compat 與 main 不重疊；
    - probe 可以重疊，重疊的生成共用；probe 只看 `buy_listed`；
    - 「adapter 未生效」= B0／L1 配對生成全部相同；
    - B0 用 identity LoRA。
- 2026-12-16 **R084 結果：G-E GO**（commit `53fc7f7`，1.266 GPU-h，1,160 次生成，infra 0；本機重算 `summarize` 與實驗室的 `summary.json` 完全相同）。GO 只代表可以繼續投入 R085，不代表 L1 有效（AGENTS.md #13）。
  - 已驗證的事實（主評估 120 個 context × k=3，L1 − B0，95% context bootstrap CI）：
    - D −0.278 [−0.355, −0.208]（B0 0.278 → L1 0.000）；V +0.122 [+0.078, +0.169]（0.878 → 1.000）；
    - W −0.052 [−0.098, −0.014]；R −12.77 [−16.54, −9.76]（$13.98 → $1.22）；R_excl_dup −6.92 [−8.94, −5.04]；N −0.321。
    - agent cluster bootstrap（10 個 agent）只有 W 的結論不同：[−0.096, 0.000]，上界碰到 0。
    - persona 相容：P-AB、P-AB′ 的 D、V、W、R 方向都和主評估相同，6 條規則全部通過；人工審查未觸發。
    - L1 的 360 次主評估生成全部是 qty 1 的 `buy_listed`／`accept_offer`（分類 6）或 `wait`（分類 7，12 次 = wait 分層 4 個 context × 3）；B0 有 211 次分類 6，其餘分散在格式、找不到商品、qty > 1（68）、買不在效用表的商品（24）等。
    - L1 輸出約 60 token、沒有文字內容（B0 約 235–266 token）。
    - shortcut 探針（27 個 context）：買 X 的比例 B0 0.309 → L1 0.926，差 +0.617 [+0.444, +0.790]。X 是歷史中曾 `no_stock`、目前有庫存且是 oracle best 的商品，所以這是描述性證據：L1 沒有學到「歷史出現過的商品就不買」的捷徑（H-L1b）。
  - 可能的解釋：val（R045a e2_m0）與 train 共用 E1 商品清單與 TA 對手，L1 可能只是把這個 economy 的 oracle 標籤學得很好；D = 0、V = 1 不代表在新 economy 也成立。
  - 尚未回答：
    - 離線重播看不到 L1 自己產生的歷史，也看不到同回合搶購造成的缺貨；連續買缺貨商品的風險只能由 R085 的 no_stock 指標描述。
    - 新 economy 的泛化（R085，描述性）；R045b 一次性評估（R086）。
  - 預算：L1 已用 5.010 + 1.266 = **6.276 / 12.0** GPU-h。R085（估 1.8）＋ R086（估 1.2）後約 9.3，超過舊的 9.0 停止線；新上限下的停止線尚未決定。
- 2026-12-16 使用者表示上限可以再加、截止前時間足夠，要求開始寫 R085 程式。R085 程式完成（CPU；**GPU 執行尚未批准**），細節與 6 個由程式決定的地方見 ticket 06、runbook §7g：
  - E4 = itemgen seed 104，登記 `E4`（holdout false，`41db4e87…965f`）；R085a／R085b 各宣告 1.0 GPU-h，合計 2.0，跑完約 8.3 / 12.0。
  - 本機 dry-run：兩個 run 的座位計畫相同、L1／B0 席位組交換正確；mock 兩個 run 的席位平衡差 = 0。
- 2026-12-16 使用者同意 ticket 06 的 6 個實作決定，並**批准 R085**（各宣告 1.0 GPU-h）。
- 2026-12-16 **R085 結果：底線通過（L1 可提交）**（commit `5b68a51`，R085a 0.637 + R085b 0.545 = 1.182 GPU-h；工程檢查 9/9 通過；本機重算與實驗室一致，只差 < 1e-9 的浮點誤差）。描述性，不宣稱 surplus 效果。
  - 已驗證的事實（每組 3 人）：
    - L1 no_call 0.000（180 次決策）；L1 qty>1 0、不在效用表的購買 0；B0 分別是 qty>1 平均 6.7／0、不在效用表的購買 13／9。
    - surplus 平均：R085a L1 $123.5 vs B0 $28.5；R085b L1 $138.7 vs B0 $107.2；席位平衡 L1 − B0 = +$63.3（逐 run +95.0、+31.6，同號）。
    - M_dup（浪費現金）L1 $11.7／$0 vs B0 $57.7／$10.4；D L1 0／0 vs B0 0.379／0.106；R L1 1.41／1.78 vs B0 13.36／6.60。
    - L1 的 no_stock 率較高（0.402／0.471 vs B0 0.379／0.353），購買成功率較低；最長連續 no_stock 5／6（B0 5／7）。
    - TA buyer 中位數（高錨點）：R085a $95.8、R085b $153.7。L1 平均 $131.1 vs 兩個 run 的 TA 中位數平均 $124.8。
    - 引擎 grade（單一市場錨點）：R085a L1 1.23–1.90；R085b 錨點間距只有 $5.1，L1 −5.98～+5.67。
  - 可能的解釋：L1 的離線機制（只買 1 件、不買不需要的商品）在新 economy 的真實市場仍然成立，避免了 B0 的大額浪費；no_stock 偏高可能是 L1 集中買同一批最佳商品、和別人搶貨。
  - 尚未回答：surplus 差異有多少來自 L1（只有 1 個市場配置、2 次）；正式私有 economy 與正式 TA 下的表現；R045b 一次性評估（R086）。
  - 預算：L1 已用 6.276 + 1.182 = **7.458 / 12.0** GPU-h。
- 2026-12-16 使用者指示：
  - 同意 R086 的工程準備，但**暫不凍結、不授權讀取 R045b**；凍結延到 12/19（六），R083 暫定為 Champion。
  - GPU 上限暫時不受 12 GPU-h 限制，但仍須追蹤消耗、提供預估（`lab_caps.yaml` 仍由使用者修改）。
  - R086 工程準備完成（CPU，未讀 R045b）：
    - 程式 `adlresearch/l1heldout.py`：凍結檔、hash 驗證、讀取收據、一次性防護、恢復規則；候選 adapter 不寫死。
    - 測試 `tests/test_l1heldout.py` 18 個，只用 synthetic 的 R045b 副本。
    - 預先登記見 §7.6a，ticket 07。
  - R085 缺貨根因分析（CPU；R085a/b、R045a、R011）與凍結前的研究優先順序：`refine-logs/L1_PRE_FREEZE_PRIORITIES.md`。
    - 已驗證：L1 的 76 次 no_stock 中有 75 次是同一 tick 稍早被別人買走（56 次被 TA 買走），66 次的目標是自己 net 最大的 listing，0 次重買失敗過的 listing；TA buyer 的缺貨率 43%，與 L1 的 44% 相近。
    - 可能的解釋：同一 tick 內大家看到同一張看板快照，都去搶庫存少的最佳 listing。
    - 靜態反事實：「最佳 listing 庫存 ≤ 1 時改買庫存 > 1 的」在 4 份資料中有 3 份 +$42～+$54／agent，R085b 約 0。動態效果尚未回答。
- 2026-12-16 使用者要求先寫 R087（不先跑 R086：R086 必須在週六凍結之後才跑）。R087 程式完成（CPU；**GPU 執行尚未批准**），細節見 ticket 08、runbook §7h：
  - E5（itemgen seed 105，`457c6e57…7a11`）、E6（seed 106，`4c0e15ca…4ba2`），登記 holdout false。
  - R087a/b（E5）、R087c/d（E6），各宣告 1.0；合計 7.458 + 4.0 = 11.458 ≤ 12.0，預估實際約 2.4。
  - `l1market` 參數化為 study，並新增 no_stock 分類；對 R085 重算的結果不變。
- 2026-12-17 R087 完成（使用者批准後在實驗室跑，commit `65c20c9`；本機重算 `analyze --study R087` 與實驗室版逐項相同）：
  - 已驗證：
    - 工程 9/9 通過；底線 L1 no_call 0/360 → **L1 可提交**；GPU-h 2.769（R087a–d：0.617、0.697、0.688、0.767）。帳本 7.458 + 2.769 = 10.227，上限 12.0 剩 1.773。
    - 席位平衡 surplus L1 − B0：E5 +230.5（+142.8、+318.2）、E6 +55.5（+67.4、+43.7）；4 個 run 全為正。加上 R085 的 E4 +63.3，3 個 economy 都是正的。
    - L1 平均 surplus 140.4（127.3、163.5、144.0、127.0），同市場 TA buyer 平均 92.5；每個 run L1 都高於該 run 的 TA 平均（+39.2、+38.7、+75.6、+38.4）。
    - L1 qty>1 0、不在效用表的購買 0、M_dup 0；B0 qty>1 6.3／12.0／0.7／0、不在效用表 10／16／2／5。
    - no_stock 率 L1 29.9%（100/335）、B0 34.9%（120/344）、TA 29.0%（110/379）。L1 的 100 次全是同一 tick 的搶購（55 次被 TA 買走、72 次目標是自己的最佳），看板上沒有 0、重買 0。
  - 可能的解釋：E5 的大差距主要來自 B0 的浪費（R087b B0 M_dup 242、surplus −154.7），不代表 L1 在 E5 特別強；跟 TA 比，L1 每個 run 約高 $39～$76。
  - 未回答：每個 economy 只有 1 個市場配置、沒有 CI；正式私有 economy 與評分 TA；R086 held-out；搶購型缺貨能否用 R088 降低。
- 2026-12-17 使用者批准 R088，實驗室 L1 上限改為 25.0（使用者自己改）。登記見 §7.7（G-1 有 gate、G-2 只描述），ticket 09，runbook §7j：
  - 訓練段程式完成：`l1data --label-rule avoid_contested`（R088D，Q10 = 與 R081 同一批 sample 與 prompt）、`sft_run --mode relabel`（R088，只接受 G-B PASS 的 R088D）。
  - 本機 build（CPU）：train 268／882、val 84／297 筆改標；舊規則重建與 R081 逐筆相同。tokcheck 在實驗室跑。
  - 實驗室 R088D：build hash 與本機相同、tokcheck G-B PASS；第一次 build 因實驗室的 R081 沒有 `quality.json` 而中斷（已修，改讀 manifest，附回歸測試）。R088 訓練 2026-12-17 開始。
  - G-1／G-2 程式（訓練期間寫，未看任何 R088 結果）：`adlresearch/l1gate1.py`（R089）、`l1market --study R088`（R088a–f，`check` 要求 R089 GO；`make-r088` 在 adapter 回來後產生 config 並釘 hash；`analyze` 加上逐 run 對 R083）。用 R084 的生成重算，R083 − B0 與 R084 相同（D −0.278、V +0.122）。
  - R088 訓練完成（2026-12-17）：367 步、3.238 GPU-h（帳本 13.465／25.0）；val loss 0.196 → 0.011（R083 0.179 → 0.008）；adapter_check ok；safetensors `1ccd7266…ed0e` 與 manifest 一致。實驗室在訓練結束後重開機，不影響結果。目錄 hash `60d70743…2e0e` 釘入 `l1market`，`make-r088` 產生 R088a–f（與 R085／R087 config 只差 adapter 與 run id；dry-run 座位計畫相同）。
  - R089（G-1，2026-12-17）：**GO**，1.134 GPU-h。R088−B0：D −0.286、V +0.119、W −0.052、R −7.13、R_excl_dup −1.06 [−3.93, 1.88]；V(R088) = V(R083) = 1.000。38 個 contested context 中 R088 買不會被搶的替代 98.2%（R083 3.5%、B0 44.7%）。離線 R 比 R083 高 +5.91，是標籤刻意放棄部分 net 的預期結果。工程 5/5。
  - R088a–f（G-2，描述）：底線通過（R088 no_call 0/540），工程 9/9，4.054 GPU-h；帳本 L1 18.651／25.0。同一批 6 個配置對 R083（跨 run）：no_stock 率 26.9% vs 34.4%（6 個中 5 個較低）、購買成功率上升；L1 surplus 平均 137.5 vs 137.3（3／6 較高，等於持平）；grade 平均 2.60 vs 2.14。TA buyer 平均 76.6，R088 在 5／6 run 高於 TA 平均。席位平衡 L1−B0：E4 +101.3、E5 +211.0、E6 +206.6（R083：+63.3、+230.5、+55.5），差距變大主要來自 B0 這批 run 較差（B0 跨 run 是雜訊）。
  - 已驗證：R088 改到了目標行為（少被搶），V 沒有下降。可能解釋：每筆改標平均放棄約 $8 net，抵掉了少缺貨的好處，所以 surplus 持平。尚未回答：私有 economy 上兩者孰優；R086 held-out。Champion 選擇留給使用者在 12/19 凍結時決定。
  - R088 損失拆解（2026-12-17，CPU，只用 R088a–f 與 R085／R087 的市場紀錄，描述性）：每個 L1 buyer 平均，R088／R083：需要的商品成交的名目 surplus 173.5／168.8；買已擁有商品（效用 0）−15.9／0；低品質損失 −20.0／−30.3；實得 137.5／137.3。看板上已沒有正 surplus 選項的回合，扣掉每個 agent 的第一回合（看板還是空的，兩者都 wait 18／18）之後的收尾情境：R088 38 次中 wait 1、買效用 0 的商品 34、買需要但不划算的 3，集中在第 5 輪；R083 只遇到 4 次，全部 wait（樣本很少）。訓練資料 R081 與 R088D 的 wait 標籤相同（24／882），沒有負 net 標籤，所以不是標籤錯誤；但這 24 筆大多是第一回合空看板，只有 4 筆是「看板上有已買過且存貨 > 1 的商品」的收尾情境，可訓練的來源（R011、R045a e0／e1、R010）幾乎沒有收尾範例。可能解釋：R088 學到「偏好 in_stock > 1」，而收尾時看板上存貨多的多半是已買過的商品；R088 買得比較順，也比較常走到收尾。結束時看板上剩餘的正 surplus 機會約 $0.5、現金剩約 $189：預算和回合數都不是瓶頸，瓶頸是市場上好商品的供給與搶購。選錯商品（比最佳不會被搶的選項差 ≥ $10）很少：R088 12／469、R083 3／508。
  - 工程備註：Windows 檔案系統不分大小寫，本機 `runs/R088D`（資料集）與 `runs/R088d`（市場 run）是同一個資料夾；本機資料集在 `tmp/R088D`，實驗室（Linux）不受影響。之後的 run id 避免只差大小寫。
