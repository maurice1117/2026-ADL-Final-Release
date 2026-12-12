# Experiment Plan — Round 1：診斷型 Baseline（B0–B3）

**Problem**：在固定引擎與 Qwen3.5-4B 下，Seller（P1）與 Buyer（P2）要穩定勝過 TA 錨點（PROBLEM_ANALYSIS D1）。
**本輪目標**：建立**可重複、具診斷價值**的 baseline，回答「瓶頸在哪」，**不追求最高分**。
**Date**：2026-12-07　**狀態**：Round 1 計畫。**M3、M4 已由文末「Round 2 修訂」取代（2026-12-09，使用者核准）。**
**依據**：`docs/research/PROBLEM_ANALYSIS.md`、`RESEARCH_MAP.md`、`TECHNIQUE_CATALOG.md`、`research-wiki/`（8 篇論文；claims/experiments 目前為空）。

標記：**[程式]** 已查證程式碼；**[估]** 未實測的粗估，M1 會校正；**[待確認]** 需使用者決定。

---

## 0. 一頁摘要

- **2×2 因子設計 × 2 角色**：模型（Raw / Official-SFT）× Persona（Default / Strategy）。
- **只需 2 次訓練**：B2、B3 共用同一個 SFT LoRA（persona 是推論時的變數），每個角色 1 次 → 共 2 次 SFT。
- **四個變體同場評估**：4 個變體放進同一次 `run_economy`，在同一批市場、同樣的 TA 對手下比較（成對比較，降低變異、也省算力）。
- **先跑 CPU 與小型 GPU pilot**（M0、M1，≈ 2 GPU-h），量到實際的每市場時間與變異後，才決定完整矩陣的規模。
- 總預算粗估 **≈ 15–25 GPU-h（A100 級）**[估]，建議上限 25 GPU-h [待確認]。

---

## 1. 官方限制檢查（問題 1）

| 項目 | 規定 | B0–B3 是否符合 |
|---|---|---|
| LoRA | PEFT safetensors、rank ≤ 32、只含 language-model 層、不可用 DoRA | B0/B1 用 example_student 的未訓練 identity adapter（等同 base model）[程式]；B2/B3 自訓 r=16 LoRA ✅ |
| 推論設定 | vLLM 0.25.1、temp 0.7、top_p 0.95、原始 chat template + `qwen3_coder` parser | 本地評估沿用 `configs/models.yaml` ✅ |
| Thinking | 預設關閉，`agent.yaml` 只能設定 `reasoning` | 本輪**四組全部關閉**（固定變因；TA 為開啟）✅ |
| Persona | ≤ 8,000 字元、不能改規則／工具 | Strategy persona v1 是單一檔案，需 ≤ 8,000 字元，並以 `check_submission.py` 檢查 ✅ |
| 訓練資料 | 官方資料、自產資料皆可；可針對 TA LoRA 訓練；**不可**直接使用或降 rank TA LoRA | 只用 `miulab/ADL26W-final-train` ✅；TA LoRA 只當對手 |
| 重現性 | `training/` + `download.sh`，不需私人憑證，否則 0 分 | SFT notebook 的核心程式放在 `training/`，由 notebook 呼叫；資料從 HF 公開下載 ✅ |
| 付費模型 | D4：未經同意不使用 | 本輪不使用 ✅ |
| 本地設定修改 | 評分使用 TA 版引擎；不可依賴改設定 | 只在**本地評估**用 config 副本（`market_count: max`、`save_trajectories: true`、item list）。這些只影響我們的量測，不影響提交 ✅ |

> 注意：B0/B1 只是研究對照組，最終不會提交「未訓練 LoRA」。

---

## 2. Claim Map 與研究問題（問題 2）

| Claim / RQ | 比較 | 為何重要 | 最低可信證據 |
|---|---|---|---|
| **RQ0 底線診斷** | B0 本身 | AGENTS.md #2：先看失敗行為，再談訓練方法 | 失敗分類表（§7），涵蓋 ≥ 每角色 15 個 agent-market |
| **RQ1 Persona 的槓桿**（主要） | B1 − B0 | 若零訓練成本的 persona 就能修正主要錯誤 → 瓶頸是「知道該怎麼做」而非能力 | 錨點分數差的 95% CI 不含 0，且錯誤分類有對應移動 |
| **RQ2 官方資料 SFT 的淨效益**（主要） | B2 − B0 | 官方資料與現行環境有分布落差（PROBLEM_ANALYSIS §6），可能有益（格式），也可能有害（策略數值） | 同上，並拆成「格式錯誤率」與「策略錯誤率」兩個面向 |
| **RQ3 交互作用** | (B3 − B2) − (B1 − B0) | SFT 會不會讓模型不再聽 persona（instruction-following 被沖淡）？決定下一輪要投資資料還是 persona | 交互作用的點估計與 CI；預期 CI 會偏寬，屬探索性 |
| **RQ4 角色差異** | Buyer 與 Seller 的 B0 錨點分數 | P2（Xia 2024）：buyer 比較難；決定資源偏向哪個角色 | 兩角色 B0 的錨點分數與失敗分布 |

**Anti-claims（要排除的解釋）**
- 「B1 > B0 只是因為 persona 比較長／抽樣運氣」→ 同場、成對比較 + 多個 rotation。
- 「B2 的提升只來自格式修正」→ 拆成 `no_call_turns`／無效 action 率與策略指標分開報告。
- 「差異來自座位上的庫存組合」→ 開啟 rotation，每位 seller 輪過每份庫存。

**假設（Hypotheses，事前登記）**
- H1：B1 > B0，主要來自策略錯誤減少（重複購買、高於價值買進、商品漏掛價），而非格式。
- H2：B2 的格式有效率 ≥ B0；策略上 buyer 可能變差（官方資料是多件遞減價值、$150 預算 → 可能學到重複購買或過度保守）。
- H3：B3 − B2 < B1 − B0（SFT 降低 persona 的效果）。
- H4：Buyer 的 B0 錨點分數低於 Seller。

---

## 3. 實驗設計（問題 3）

### 3.1 四組定義

| 組 | LoRA | Persona（1 個檔案 → 播放 1·1·1） | Thinking |
|---|---|---|---|
| B0 | identity（= base） | Default：官方範例一句話 persona | off |
| B1 | identity | Strategy v1 | off |
| B2 | Official-SFT（每個角色各一個） | Default | off |
| B3 | Official-SFT | Strategy v1 | off |

**為什麼每組只用 1 個 persona 檔案**：3 份相同 persona 的複本 = 3 個重複樣本，不會把「persona 組合（D2 投資組合）」和本輪要回答的問題混在一起。投資組合留到下一輪。

### 3.2 控制變因（固定）
Base model、解碼參數、thinking off、引擎版本（git commit 記錄）、TA 對手（已釋出的 TA LoRA，thinking on）、market 規格（5 sellers × 10 buyers、5 rounds × 6 turns、phase 的 channel 設定）、Default persona 文字、Strategy v1 文字（凍結後不得修改）、SFT 超參數（§6.3）。

### 3.3 自變數
- 模型：Raw vs Official-SFT
- Persona：Default vs Strategy v1
- 角色：Seller（Phase 1 設定）／Buyer（Phase 2 設定），分開執行、分開分析

### 3.4 評估方式（per role）
- **Seller**：`run_economy.py --phase 1`（本地 config 副本）。4 個變體 × 3 複本 = 12 位學生 seller，加上 3 位 TA 錨點 = 15 → 剛好 3 個 5-seller 市場，買方全是 TA buyer。[程式：casting 規則]
- **Buyer**：`--phase 2`。12 位學生 buyer + 3 位 TA 錨點 = 15 → `market_count: max` → 2 個市場（8/7 人，不足 10 人時由 TA buyer 補位，補位者不計分）。
- Rotation 開啟（官方設定）：每個市場跑 5 次，庫存輪流換座位。
- 開跑前先用 `--dry-run` 確認座位分配符合上述設計（M0）。

### 3.5 指標
**決策指標（primary）**
1. **錨點分數**：沿用官方公式（TA 第 10／80 百分位 → 0.15／0.85，不設上限），每個 economy 算一次。**以同一變體 3 個複本的平均**作為診斷主指標。
2. **相對 TA 的原始差**：(我方 agent 原始分數 − 同市場 TA 錨點平均)，用來降低錨點只有 3 人造成的雜訊。

**次要指標**
- 官方取最佳者分數（3 個複本取最佳）：只作為參考，因為取最大值會向上偏誤。
- 格式面：`no_call_turns` 比例、`model_failures`、無效 action 比例、截斷率、JSON 修復率。
- 策略面：見 §7 的衍生指標（成交價／list 比、售出比例、重複購買、高於價值的買進、低於成本的賣出、wait 比例等）。

### 3.6 重複與統計
- **變異來源**：抽樣溫度、行動執行順序、座位分配、庫存組合、對手。
- **重複單位**：agent × market × rotation。每組每個 economy 的 seller 有 3 複本 × 5 rotation = 15 個樣本；buyer 也是 15 個。
- **成對分析**：四組在同一批市場出現 → 以 (economy, market, rotation) 為 block，對 block 內的差做 bootstrap（以「市場」為重抽單位，因為同一市場內的樣本彼此相關）。
- **判定規則（事前登記）**：效果 = 錨點分數差的絕對值 |Δ| ≥ **0.10**，且 95% bootstrap CI 不含 0；結果附方向（變好／變差）。|Δ| < 0.10 或 CI 含 0 → 記為「無法區分」，不宣稱有效果。（2026-12-07 使用者確認改用絕對值，於任何結果產生前修訂；負向效果如 B2 < B0 也算有效果。）
  - **修訂（2026-12-09，M1 後、B1–B3 任何結果產生前，使用者確認）**：主判定指標由錨點分數差改為**同一 block 內的 raw 美元差**（seller 用 profit、buyer 用 surplus，單位為每個市場的美元）。原因：M1a 的 TA 錨點間距只有 $2–15（buyer），這時 0.10 分只等於 $0.3–2，判定門檻會隨錨點浮動（見 BASELINE_REPORT §4、§5.3）。錨點分數仍照算，但只作參考，因為它是官方的評分尺度。美元門檻：**|Δ| ≥ $20／市場（兩個角色相同），且 95% bootstrap CI 不含 0**（2026-12-09 使用者確認；約為 M1a TA 平均 raw 的 16%）。
- **同場干擾**：變體之間互相競爭（例如 B1 seller 削價會影響 B0）。這接近 P1 真實情況（與同學同場），但會造成依賴關係。對最後勝出的組，在 M5 用「只有單一變體 + TA」的市場確認一次。
- **Pilot 樣本數估計**：M1 量到每個 agent-market 的標準差後，計算「偵測 0.10 差距需要幾個 economy」。若需要超過 3 個 economy，先回報使用者，不自動加跑（AGENTS.md #6）。

---

## 4. 資料切分（問題 4）

| 層級 | 內容 | 用途 | 規則 |
|---|---|---|---|
| **Training** | `miulab/ADL26W-final-train`：seller 1,208、buyer 1,091 | SFT | 依 role 分開。切出 5% 當 **val-loss set**（只用來看訓練是否正常，不用來挑模型）。若 `id` 能看出來自同一場 episode，按 episode 分組切分（M0 確認） |
| **Dev Market** | E1 = 公開 `items_example.json`；E2、E3 = 依 ITEMS.md 程序自行生成（seed 101、102） | 本輪所有比較、persona v1 的撰寫依據 | 對手：已釋出 TA（LLM, thinking on）。腳本對手（`policies.py` 7 種）只在 M5 做穩健性抽查 |
| **Holdout Market** | H1–H3 = 自行生成（seed 901–903），**現在生成、雜湊值寫入 tracker 後凍結** | 里程碑確認 | **本輪不使用**。只有在本輪結論需要決定「下一輪押哪個方向」且 Dev 結果不明確時，經使用者同意後對單一勝出組跑一次 |

- 生成器（CPU）：成本 = list × U(0.5, 0.7)、價值 = list × U(1.2, 2.0)、kind 數量 5/5/5/5/4、6 個低品級商品，從 `catalog.yaml` 抽樣。需驗證與公開檔案的生成統計一致。
- **Persona v1 只能參考 E1 的 B0 pilot transcript 撰寫**；E2、E3 的結果不能回頭拿來修改 persona，避免在 Dev 上過度擬合。

---

## 5. 最小可行 Pilot（問題 5）

### M0 — 零 GPU（本機 CPU，約 0.5–1 天工時）
1. `--mock-llm --dry-run`：確認 Phase 1/2 的 config 副本在 4 個變體時座位符合 §3.4；確認錨點計算與 `scores.jsonl` 的格式。
2. `--mock-llm` 跑一個完整的 phase：讓 Trajectory Analyzer v0 在 mock 輸出上能跑通，產出 §7 的表格。
3. **官方資料稽核**（CPU notebook `00_data_audit.ipynb`）：
   - token 長度分布（套用 Qwen3.5 template 後）；
   - tool call 的格式是否與 `qwen3_coder` 的 XML 格式一致；
   - system prompt 中是否已包含 persona 或舊版規則；
   - 是否含有 thinking 內容；
   - outcome 分布（成交率、profit），能否依 episode 分組。
4. 生成 E2、E3、H1–H3 並記錄雜湊值。

**Gate**：上述四項都通過才進入 M1。若官方 tool-call 格式與 `qwen3_coder` 不同 → 在 B2 的資料轉換中只做**格式轉換**（不做策略過濾），並記錄下來。

### M1 — 小型 GPU pilot（≈ 1.5–2 GPU-h）[估]
- **M1a**：B0-only，在 E1 上跑一個 economy，`rotate: false`。
  - Phase 1：3 個 B0 seller + 3 個 TA → 2 個市場（`market_count: max`，TA 補位）。
  - Phase 2：3 個 B0 buyer + 3 個 TA → 1 個市場。
  - 共 3 個市場，開啟 `save_trajectories`。
- **M1b SFT smoke test**：用 64 條 seller 軌跡訓練 30 step → 存成 PEFT → 用 vLLM 載入（檢查 `lora_rename` 是否正確，以及 adapter 是否真的有生效：同一個 prompt 下輸出應與 base 不同）→ 跑 1 個 3×3 的 `run_market` 確認 tool call 能被解析。量測：GPU 記憶體峰值、tokens/s。
- **M1 要量到的數字**：每個 5×10 市場的實際時間、`no_call` 比例、每個 agent-market 的分數標準差、SFT 的 tokens/s 與記憶體。

**Gate（M1 → M2）**
- 實際時間 > 40 分鐘／市場 → 停下，重新估算預算並問使用者（可能改用 L4 多開、或縮減矩陣）。
- B0 的 `no_call` > 20% → 格式是第一瓶頸。B1 仍照計畫跑，但 RQ2 會被解讀為「格式修正」，需要在報告中標明。
- SFT smoke 時 LoRA 沒有生效或 parse 失敗 → 停止，先修 pipeline。

### M2 — 撰寫 Strategy persona v1（無 GPU）
依據：M1a 的失敗分類 + 公開文件中的事實（list price 錨點、只有第 1 件有價值、行動經濟、訊息無約束力、低品級與評價）。每一條規則都要註明對應到哪一類失敗（AGENTS.md #1）。完成後凍結並記錄雜湊值。

---

## 6. Colab 記憶體、運算與成本（問題 6）

### 6.1 硬體建議
- **評估（vLLM）**：L4 24GB 足夠（README：weights ≈ 9GB，0.85 utilization 時 KV ≈ 250k tokens）[程式]。但 5×10 市場有 15 個並行序列、每個 prompt 約 10–20k tokens → 24GB 可能 KV 不足、需要排隊。**A100 40/80GB 較安全** [估]。
- **SFT**：A100 40GB 以上。

### 6.2 SFT 記憶體估算 [估]
| 項目 | 大小 |
|---|---|
| bf16 base weights | ≈ 9 GB |
| LoRA r=16（attn + MLP）參數、梯度與 Adam 狀態 | < 0.5 GB |
| Activations（gradient checkpointing, seq 16k） | ≈ 3–6 GB |
| **Logits（vocab ≈ 248k）** | seq 16k × 248k × fp32 ≈ **16 GB** ← 主要風險 |

→ 必須使用 **fused / chunked cross-entropy**（例如 Liger kernel 或 Unsloth），而且只對 assistant token 計算 loss。若沒有，A100 40GB 只能跑 seq ≈ 8k。
→ Qwen3.5 是 hybrid linear attention：需要 `flash-linear-attention` / `causal-conv1d` kernel，否則訓練會走很慢的 fallback 路徑。**M1b 必須確認**。
→ 評估與訓練在 Colab 上要分開兩個 runtime（vLLM 會佔滿 GPU 記憶體）。

### 6.3 SFT 設定（固定，不做搜尋）
LoRA r=16、α=32、dropout 0.05、target = LM 的 attn + MLP（不含 vision）、lr 1e-4、cosine、warmup 3%、**1 epoch**、有效 batch 約 32k tokens、max_len 依 M0 的 P95 決定（上限 16k，超過的從前面截斷到最近 6 turns 的邊界）、只對 assistant token 計算 loss、seed 0。
理由：P8（Laskar 2026）顯示 LoRA SFT 在小模型 tool-calling 上很強；本輪的目的是「官方資料能帶來什麼」，不是調參數。

> **修訂（2026-12-07，R002 後，使用者確認）**：資料改為「每個 assistant turn 一筆樣本、prompt 為 system＋最近 6 turns（與推論一致）、只對該 turn 算 loss」，不再整條截斷；超過 max_len 的樣本計數後丟棄。`train:false` 遵守、`reasoning_content` 丟棄、persona 保留、舊 window 記錄以 6-turn 重建。細節見 ticket 07。

### 6.4 預算表 [估]（M1 後校正）

| 項目 | 次數 | 單次 | GPU-h |
|---|---|---|---|
| M1a B0 pilot | 3 個市場 | 15–30 min | 0.75–1.5 |
| M1b SFT smoke + 載入測試 | 1 | — | 0.5 |
| M3 SFT full（seller、buyer） | 2 | 約 1.5–4 h（≈ 1.1k 條 × 平均 L tokens；假設 2–4k tok/s） | 3–8 |
| M4 Dev 矩陣，E1（rotation on） | P1：3 市場 × 5 = 15；P2：2 × 5 = 10 → 25 個市場 | 15–30 min | 6–12.5 |
| M4+ 擴到 E2、E3（**有條件**，見 §8） | 再加 50 個市場；或改 `rotate:false` → 再加 10 個市場 | — | 2.5–25 |
| M5 單變體確認 + 腳本對手抽查 | ≈ 6 個市場 | — | 1.5–3 |
| **必跑合計（M1–M4 E1）** | | | **≈ 10–22** |

- Colab 費用 = GPU-h × 當前 CU 費率（A100 的費率明顯高於 L4，請以 Colab 的當前價格為準）。
- **建議本輪上限：25 GPU-h** [待確認]。超過時停下來回報，不自動加跑。
- 長時間執行：結果寫到 Google Drive，斷線後用 `--resume RUN_DIR` 接續 [程式]。

### 6.5 Notebook 規劃（AGENTS.md #12）
| Notebook | 執行環境 | 內容 |
|---|---|---|
| `00_data_audit.ipynb` | CPU（本機或 Colab） | M0 的資料稽核 |
| `01_eval_market.ipynb` | Colab GPU | 參數化：variant 清單、phase、item list、rotate；安裝 repo（`pip install` 從 git，不上傳大型程式包）；啟動 vLLM；`run_economy`；把結果寫到 Drive |
| `02_sft_official.ipynb` | Colab GPU | 呼叫 `training/` 中的程式（以後提交時重現要用）；參數：role、smoke/full |
| Trajectory Analyzer | **本機 CPU** script | 讀取從 Drive 下載的結果目錄；不需要 GPU，因此不必做成 notebook |

---

## 7. Trajectory Analyzer 規格（問題 7）

**資料來源** [程式]：`markets/<id>/transcript.jsonl`（每個 action）、`events.jsonl`（需 `save_trajectories: true`；含 prompt 與輸出）、`inference.jsonl`（每次模型呼叫的 outcome 與 token 用量）、`scores.jsonl`、`economy_stats.json`、`agents.jsonl`。

### 7.1 每個 turn 的紀錄
run_id、variant（B0–B3）、role、economy／item list、market_id、rotation、round、tick、agent_id、persona_hash、LoRA_hash、tool、args、action 結果（accepted／rejected＋錯誤類型）、`no_call`／`model_failure`／截斷／JSON 修復、輸出 token 數、`private_state` 長度與內容、當下的現金／庫存／profit_so_far。

### 7.2 每個 agent-market 的衍生指標
| 類別 | Seller | Buyer |
|---|---|---|
| 結果 | profit、相對 TA 差、錨點分數 | surplus、相對 TA 差、錨點分數 |
| 格式 | no_call 率、無效 action 率、截斷率 | 同左 |
| 行動經濟 | 有掛價的商品比例、第一次成交前用掉的 turn、wait／訊息比例 | 第一次購買的時間、wait／訊息比例 |
| 定價 | 成交價／list、低於成本賣出次數、各 kind 的售出比例、未售庫存 | 成交價／list、**高於價值買進**次數、各 kind 的覆蓋率 |
| Buyer 特有 | — | **重複購買**件數與浪費的現金、還需要但沒買到的商品、剩餘預算 |
| 品質 | 交付的低品級件數 | 收到的低品級件數、`post_review` 次數 |
| 談判 | offer 被接受率、到期率 | 接受第一個 offer 的比例（P3 的 first-proposal bias） |
| 記憶 | private_state 使用率 | 同左 |

### 7.3 失敗分類（對應 PROBLEM_ANALYSIS §7 的 7 個能力面向）
F1 格式／no-call、F2 行動浪費、F3 估值錯誤（低於成本賣出／高於價值買進）、F4 狀態追蹤錯誤（重複購買、忘記之前的承諾）、F5 被訊息誤導、F6 品質／評價處理、F7 其他。
規則可判定的類別（F1–F4、F6）自動標記；F5、F7 每組抽樣 10 個 agent-market 人工標註。

### 7.4 輸出
每組 × 角色的指標表、成對差與 bootstrap CI、失敗類別分布的長條圖、每類 3 個代表性 transcript 片段。

---

## 8. 成功條件、停止條件與優先順序（問題 8）

### 8.1 本輪成功條件（診斷型）
1. 四組 × 兩角色都在 E1 上完成可重現的評估（config、commit、persona 與 LoRA 的雜湊值都有紀錄）。
2. RQ1、RQ2 都有效果量與 CI（即使結論是「無法區分」也算成功）。
3. 失敗分類表能指出每個角色**最大的一到兩個失敗類別**。
4. 寫出下一輪的方向決策（§8.3），並更新 Research Wiki（experiments、claims）。

### 8.2 停止條件
| 條件 | 處理 |
|---|---|
| 累計 GPU-h 達上限（建議 25） | 停止，回報 |
| M1 單市場 > 40 分鐘 | 停止，重新估算預算 |
| SFT smoke：LoRA 未生效或 parse 失敗 | 停止 B2／B3，先修 pipeline；B0／B1 仍可繼續 |
| B2 val-loss 不下降或發散 | 不重跑調參；記錄後直接用這個 checkpoint 評估（本輪目標是診斷） |
| E1 結果已清楚（CI 不含 0，且四組排序明確） | **不擴到 E2、E3**，省下預算 |
| E1 結果模糊 | 先用 `rotate:false` 在 E2、E3 各補一輪（≈ 10 個市場）；仍模糊就停下來問使用者 |

### 8.3 結果 → 下一輪決策（事前寫好，避免事後合理化）
| 觀察 | 解讀 | 下一輪候選（需使用者決定） |
|---|---|---|
| B1 ≫ B0，B2 ≈ B0 | 瓶頸是策略知識；官方資料幫助不大 | Persona 投資組合（D2）＋ 規則專家蒸餾（T4.3） |
| B2 ≫ B0，主要來自格式修正 | 格式是瓶頸 | 重新格式化官方資料（T4.1）＋ 負樣本（T4.4） |
| B2 < B0（尤其是 buyer） | 分布落差有害 | 改用現行引擎自產的軌跡（T4.3／T4.2），官方資料只取格式部分 |
| 交互作用為負（B3 − B2 ≪ B1 − B0） | SFT 會沖淡 persona | SFT 時在 system prompt 中放入 persona（persona-conditioned SFT） |
| Buyer 遠落後於 Seller | 與 P2 一致 | 預算往 buyer 傾斜 |

### 8.4 執行順序
| 里程碑 | 目標 | 執行 | Gate | 成本 | 風險 |
|---|---|---|---|---|---|
| M0 | 管線、資料稽核、生成 item list | mock dry-run、資料稽核、Analyzer v0 | 4 項檢查通過 | 0 GPU | 官方格式不相容 |
| M1 | B0 底線與成本校正 | M1a 3 個市場；M1b SFT smoke | §5 的 Gate | ≈ 2 GPU-h | 市場時間超過估計 |
| M2 | Persona v1 | 根據 M1a 的失敗分類撰寫 | 凍結雜湊值 | 0 | 根據單一 pilot 撰寫 → 過度擬合 E1 |
| M3 | Official-SFT ×2 | seller、buyer 各 1 次 | val-loss 下降、能被載入 | 3–8 | logits 記憶體、linear-attn kernel |
| M4 | Dev 矩陣（E1） | P1：15 個市場、P2：10 個市場，四組同場 | §8.2 | 6–12.5 | 同場干擾、錨點雜訊 |
| M4+ | E2、E3（有條件） | `rotate:false` 補跑 | 僅在結果模糊時 | 2.5+ | 預算 |
| M5 | 確認與收尾 | 勝出組單獨 + TA；腳本對手抽查；寫 Wiki | — | 1.5–3 | — |

**必跑**：M0、M1、M2、M3、M4（E1）。**視情況**：M4+、M5 的腳本對手抽查。**本輪不做**：thinking on、persona 投資組合、資料過濾或重新格式化、自產軌跡、RL／DPO、Holdout 評估。

---

## 9. 風險與緩解

| 風險 | 緩解 |
|---|---|
| 錨點只有 3 位 TA → 錨點雜訊大 | 主指標同時報告「相對 TA 差」；以市場為 block 做成對分析 |
| 已釋出的 TA ≠ 期末 TA | 本輪只做相對比較，不宣稱期末分數 |
| 同場變體互相干擾 | M5 對勝出組做單變體確認 |
| Strategy persona 被 E1 過度擬合 | 只參考 E1 pilot 撰寫並凍結；E2／E3／Holdout 不用來修改 |
| 官方資料與 `qwen3_coder` 格式不同 | M0 稽核；B2 只做格式轉換 |
| Colab 斷線 | 結果寫到 Drive＋`--resume` |
| SFT 與評估的 vLLM 環境不一致（例如 LoRA 層名稱） | M1b 先跑載入測試（`lora_rename`） |

---

## 10. 需要使用者決定的事項

1. 本輪 GPU 上限（建議 25 GPU-h）與 GPU 類型（建議 A100；只用 L4 的話 M4 會變慢、需要分多個 session）。
2. 是否同意 B0／B1 用 example_student 的 identity adapter 代表「原始模型」。
3. 是否同意「四組同場」的設計（省算力、可成對比較，代價是同場干擾）。
4. 是否同意本輪完全不碰 Holdout。

### 14.11 R046 結果（2026-12-12，實驗室 3090；2,460 生成，infra 0，2.746 GPU-h，上限 2.8）
依 §14.6 判斷：q1、ignore、terse 都**不列為市場候選**；§14.7 分支為「都沒通過」：不跑市場、不跑 R046c。依原則 13，這只是資源決定，不是 persona 有效或無效的結論。數字來自 `runs/R046/summary.md`（差 = 條件 − 對照，95% CI 以 context 為單位 bootstrap 2000 次）。

**已驗證的事實**
1. **q1，tick 2（n=12）**：qty > 1 從 0.446 降到 0.042，差 −0.404 [−0.537, −0.275]；V 差 −0.012 [−0.037, 0.000]，W 差 0。這一組符合規則。
2. **q1，大量重買（n=60）**：qty > 1 0.794 → 0.822，差 +0.028 [−0.011, 0.067]，沒有降低。q1 因此不通過。
3. **P-ignore（n=135）**：D 差 −0.002 [−0.032, 0.029]，不通過。W 差 −0.012 [−0.025, −0.003]（只描述）。stale-copy 0.175 → 0.163。
4. **P-terse（n=135）**：D 差 +0.010 [−0.031, 0.048]，不通過。輸出 token 528 → 508，模型幾乎沒有照做「只輸出工具呼叫」。
5. **S1（機制，不可部署）**：D 差 −0.086 [−0.147, −0.027]，方向符合 H-B1；但 V 差 −0.072 [−0.114, −0.030]（V 0.931 → 0.859），輸出 token 528 → 97，qty > 1 差 −0.020 [−0.059, 0.020]。
6. S0 的 stale-copy rate 為 0.175（描述性指標）。

**可能的解釋（未驗證）**
- 「歷史裡已有的行為」壓過 persona 指示：q1 在乾淨的 tick 2 很有效，但歷史中已有 qty > 1 示範時完全無效；P-terse 也沒能讓模型改變輸出長度。這和 conversational inertia（arXiv 2602.03664）描述的現象一致。這是推測，R046 沒有直接檢驗。
- S1 的 D 下降可能有兩個來源：舊推理裡的商品 ID 被移除（stale-copy 依定義歸零），以及輸出變短、模型少寫推理。兩者在 S1 中綁在一起，分不開。V 下降可能是少了推理以後更常輸出無效呼叫，未檢查。
- q1 的 tick 2 效果只代表「第一次買」不買多件；在市場裡，自己產生的歷史會從第一次決定開始累積，q1 能否阻止 qty > 1 示範出現，離線重播回答不了。

**尚未回答的問題**
- 在市場的自產歷史迴圈中，q1 能不能讓大量重買狀態根本不出現（需要市場實驗，未登記）。
- S1 的 V 下降來自哪些錯誤類型（§11.6.5 分類尚未對 R046 做）。
- 訓練（LoRA）能不能做到 prompt 做不到的「不照抄歷史」，同時不降低 V。

## Final Checklist
- [x] 每個實驗組都對應到一個研究問題（RQ0–RQ4）
- [x] 控制變因與自變數已分開
- [x] Training／Dev／Holdout 分開，且 Holdout 本輪不使用
- [x] Pilot 先於完整運算，並設有 Gate
- [x] 必跑與視情況的實驗已分開
- [x] 未宣稱任何結果；所有數字都是 [估] 或 [程式]
- [ ] 使用者確認 §10 的四個事項

---

# Round 2 修訂：M2（Strategy persona v1）與 M4（B0 vs B1，buyer）

**狀態**：生效（2026-12-09 使用者核准 §10 全部五項；2026-12-10 使用者核准 §11 的 B4 決策 D6–D8，並已併入 §0、§1、§3.1、§4.2、§5、§6、§8；2026-12-10 R044 未過 gate，新增 §11.6 R044b，使用者核准；2026-12-11 新增 §13 R045（= R042-E，探索性市場驗證），使用者核准，`M4-explore` 上限 8.5 GPU-h；同日改為先做 go/no-go，§13.7a，D11）。本節取代上文 M3、M4 的原規劃；上文其餘內容保留作為 Round 1 紀錄。
**依據**：R011 原始 artifacts 的 B1 失敗分析（本節 §1）；§3.6 的判定規則（2026-12-09 修訂版）不變。
標記：**[資料]** 由 `runs/R011` 原始檔計算；**[估]** 推估。

---

## 0. 本輪已定的決策（2026-12-09，使用者確認）

| # | 決策 | 對原計畫的改動 |
|---|---|---|
| D1 | persona v1 同時處理 H1a 與 H1b；以機制指標做歸因，不另開單一規則的 ablation 組 | 原 M2「依失敗分類寫 persona」具體化 |
| D2 | thinking 本輪固定關閉 | 與原計畫相同 |
| D3 | 實驗室 3090 時數不計入 25 GPU-h 上限；另立帳本，每個里程碑開跑前由使用者核准時數上限 | 原計畫 §6.4 的上限只管 Colab |
| D4 | 本輪不做 M3；M4 只比較 B0 與 B1 | **改寫原 M3、M4**：原 M4 為 B0–B3 × 兩角色。RQ2（SFT 效益）、RQ3（交互作用）**延後**，不是放棄 |
| D5 | AGENTS.md #12 例外由 M1 延伸至 Round 2 的 M2、M4 | （已確認） |
| D6 | （2026-12-10）B1 的價值計算納入品質折扣：`quality_varies` 商品以低品級價值（`low_grade_utility` × 效用）計 | persona v1 內容；新增描述性指標 M_qv（§4.2） |
| D7 | （2026-12-10）M_miss 改為只計「選品錯誤」：重複購買交給 M_dup，購買失敗另列環境指標 | §4.2 定義事前修訂（任何 B1 結果產生前） |
| D8 | （2026-12-10）R042 前加一個離線診斷 R044（M2-diag）：單步重播 E1 觀察，比較候選 persona；三版消融只在這裡做，市場實驗仍只有 B0 vs B1（D1 不變） | 新增里程碑 M2-diag（§6、§11） |
| D9 | （2026-12-10，**看過 R044 結果後**）R044 未選出 v1（§11.4 凍結，R042 不啟動）。新增探索性診斷 R044b（M2-diag-b）：以 C0-drift、C1、C2、C3 辨識 context interference 的失敗機制；不設 gate，不追溯修改 §11.4 | 新增 §11.6；新里程碑 M2-diag-b（上限 2.0 h） |
| D10 | （2026-12-11，**看過 R044、R044b 結果後**，使用者核准）不改寫 persona，先做探索性市場實驗 R045（= R042-E）：B0、P-AB、P-AB′ 各自在 E1 的 3 個 matched market configuration 中產生自己的歷史；不選 v1、不啟動 R042、不改 §11.4 | 新增 §13；新里程碑 M4-explore（上限 8.5 GPU-h）；D8 改為「確認性市場實驗（R042／R043）仍只有 B0 vs B1；探索性 R045 例外」（§13.2） |
| D11 | （2026-12-11，R045 開跑後、**任何 R045 市場結果被檢視之前**，使用者決定）R045 改為先做 go/no-go：先跑 R045b（P-AB）的 e0 一個市場，與 R011 的 B0 e0 比較，通過才跑其餘 8 個市場 | §13.7 的執行順序改寫；新增 §13.7a（門檻沿用 §4.2／§4.5）；§13.6、§13.8、上限 8.5 不變 |

---

## 1. 依據：B1 失敗分析摘要（R011，1 市場，B0 n=3、TA n=7）[資料]

- B0 buyer 30/30 回合全部 `buy_listed`，`private_state` 使用率 0%（TA 97–100%）。
- **H1a 機制（狀態理解）**：已無剩餘效用的商品會從 `utility_of_next_unit` 消失（不顯示 0）；B0 仍用第一回合記下的靜態效用並把賣家庫存當成自己的需求而重買（原文：「I already bought one, but there are 3 left」）。重複購買浪費：B0 平均約 $105／人，TA 約 $53。
- **H1b 機制（品項選擇）**：~~B0 在 10–20/29 個購買回合中，看板上有 surplus 至少高 $10 的可買品項卻沒選（TA 2–6）。~~（2026-12-10 更正，見下方「更正」；原腳本未保存，無法重現此數字。）B0 取得的高價值單位（效用 ≥ 37）1–5 個，TA 6–10 個。缺貨次數兩組相近。
- ~~粗略拆解：把重複購買浪費加回後，B0 平均約 $70，TA 約 $167 → 重複購買約佔落差 1/3，選擇效率約 2/3。~~（2026-12-10：「選擇效率約 2/3」不成立，見下方。）

**更正（2026-12-10）[資料]**：用 analyzer 的 M_miss（ticket 01，分母 = 全部 30 回合）重算，並把「錯過」拆成三個來源：

| agent | 錯過總數 | 重複購買回合 | 購買失敗（`no_stock`） | 真正選錯品項（成功、有價值的購買，另有淨賺高 ≥ $10 的品項） |
|---|---|---|---|---|
| B0 r1 | 24 | 15 | 6 | 3 |
| B0 r2 | 19 | 2 | 10 | 7 |
| B0 r3 | 23 | 5 | 14 | 4 |
| TA 7 人 | 6–14 | 0–3 | 4–12 | 0–2 |

- 舊版 M_miss 把重複購買（實際 surplus 為負）也記成錯過，與 M_dup 重疊，無法分開歸因 → D7。
- 購買失敗幾乎都是「看板有庫存、同一輪被別人先買走」，B0、TA 每人都約 11 次 → 環境現象，不是 B0 特有的錯誤。
- **結論**：B0 與 TA 的落差主要來自 H1a（重複購買浪費，及錢花掉後買不到高價值商品）；真正的選品錯誤（H1b）存在但較小。§5 的 Δ = $50 仍大致可用：重複購買浪費本身的組間差就約 $50（B0 $105 vs TA $53）。
- **品質等級（新發現）**：E1 有 6 個 `quality_varies` 商品，低品級值 0.4 倍效用。R011 這些商品的 42 筆成交中 29 筆交貨為低品級（約 70%；B0 8/11、TA 21/31）→「效用 − 價格」會高估這些商品 → D6。
- **每個商品只有一單位效用**：item list 建出的市場（E1、E2、E3）每個商品的效用表只有一格（`adlmarket/schema.py:113`），買過一次後下一單位價值為 0。
- **離線重播（單步、假設完美執行）[估]**：在 R011 的 290 個有候選的 buyer 回合上，「選淨賺最高」每次決策期望 surplus $12.3，「選價值最高」$12.5；加上品質折扣後分別為 $15.1、$14.6。可負擔且淨賺為正的候選中位數 13 個（最多 20）→ 不開 thinking 時的計算負擔是主要風險 → D8。
- 同市場內 SD：**B0 $113.5、TA $29.5**。B0 的變異主要來自重複購買的極端值（r3：−$147）。
- 限制：1 個市場、n=3；「錯過更好選擇」以回合開始時的看板快照計算，會略為高估。

---

## 2. Claim Map

| Claim | 為何重要 | 最低可信證據 | Block |
|---|---|---|---|
| **C1（主要）**：明確規則的 persona 能提高 B0 buyer 的 surplus | 決定下一輪投資 persona 還是模型能力（thinking／訓練） | M4：B1−B0 同市場美元差 ≥ $20／市場 且 95% CI 不含 0（§3.6 規則，不變） | M4-main |
| **C2（機制歸因，支持 C1）**：改善分別來自 H1a 與 H1b | D1 合併兩條規則，必須用行為指標說明是哪一條起作用 | 機制指標 B1−B0 方向正確且 CI 不含 0（§4.2） | M4-pilot、M4-main |

**Anti-claims**
| 要排除的解釋 | 處理 |
|---|---|
| 改善只是因為 persona 較長、抽樣運氣 | 同市場成對比較；長度對照組**不做**（成本），在報告中列為限制 |
| persona 對 E1 過度擬合（依 E1 transcript 撰寫） | confirmatory M4 只在 **E2、E3** 執行；E1 只用於 pilot |
| 差異來自對手（TA）行為不同 | B0、B1 同市場、同一批 TA |
| 機制指標改善但分數沒變 | 預先寫好解讀（§6），不事後合理化 |

---

## 3. 實驗設計

### 3.1 組別

| 組 | LoRA | Persona | Thinking |
|---|---|---|---|
| B0 | identity（= base） | 官方範例一句話 | off |
| B1 | identity | Strategy persona v1（buyer）：P-AB 或 P-AB′，由 R044 依 §11.4 的事前規則選定（含 D6 品質折扣） | off |

- 角色：**只有 buyer（Phase 2 設定）**。（已確認） 理由：R010 B0 seller 幾乎沒有失敗（只有 F2 1/3），沒有證據支持 seller persona 的需求；seller 的 B1 延到有失敗證據時再做。
- 控制變因：base model、解碼參數、thinking off、引擎 commit、TA 對手（thinking on）、市場規格（5 sellers × 10 buyers、5 rounds × 6 turns）、兩份 persona 文字（凍結後不得修改）。

### 3.2 市場配置
- 每個市場 10 位 buyer：**B0 × 3、B1 × 3、TA × 3（錨點）、TA × 1（補位，不計分）**。
- `rotate: false`（每個 economy 1 個 buyer 市場 = 1 個 block）。rotation 只換 seller 座位，對 buyer 的成對比較貢獻小，卻讓成本變 5 倍。
- Block = (economy, market)。每個 block 的差 = mean(B1 的 3 人) − mean(B0 的 3 人)。

### 3.3 資料切分
| 用途 | 市場 | 規則 |
|---|---|---|
| 撰寫 persona v1 | E1（R011 transcript） | 已使用 |
| M4-pilot | E1 | 非確認性；結果只用於 gate 與至多一次 persona 修訂 |
| **M4-main（確認性）** | **E2、E3**（各半） | 看到結果後不得修改 persona 或判定標準 |
| Holdout | H1–H3 | 本輪不使用 |

---

## 4. 指標

### 4.1 主判定（不變，§3.6 修訂版）
B1−B0 的同 block raw surplus 差（美元／市場）：|Δ| ≥ $20 **且** 95% block bootstrap CI 不含 0 → 有效果（附方向）；否則「無法區分」。錨點分數只作參考。

### 4.2 機制指標（次要，事前登記）
| 指標 | 定義 | 對應 | 成功（B1−B0） |
|---|---|---|---|
| **M_dup** | 每 agent-market 的 `wasted_cash`：購買當下 `utility_of_next_unit` 中沒有該商品（或超過剩餘需求）的單位所付金額（analyzer 既有欄位） | H1a | 差 ≤ −$20 且 CI 不含 0 |
| **M_miss**（2026-12-10 修訂，D7） | 選品錯誤率。分母 = 該 agent-market 中「成功買到、且購買當下該商品在 `utility_of_next_unit` 中 > 0」的回合數；分子 = 其中回合開始的看板上，另有一個有庫存、可負擔、`utility_of_next_unit` > 0 的品項，其 (下一單位效用 − 價格) 比所買品項高至少 **$10** 的回合數。分母為 0 時為缺值。重複購買不計（交給 M_dup），失敗的購買與 wait 不計 | H1b | 差 ≤ −0.15（15 個百分點）且 CI 不含 0（門檻不變） |
| M_negbuy | 以 (下一單位效用 − 價格) < 0 買入的單位數 | H1b 副作用檢查 | 不得上升 |
| M_fail（2026-12-10 新增，描述性） | `buy_listed`／`accept_offer` 失敗次數佔購買呼叫的比例 | 環境指標（同輪被搶購） | 不設門檻，只報告 |
| M_qv（2026-12-10 新增，描述性，D6） | 成功買入的單位中屬 `quality_varies` 商品的比例 | 品質折扣是否被執行 | 不設門檻，只報告；用來區分 D6 與 H1a／H1b 的貢獻 |
| no_call 率 | 既有 | 格式回歸檢查 | B1 ≤ 20%（gate） |

- ~~舊版 M_miss 定義（分母為全部回合，失敗與重複購買都算錯過）~~：ticket 01 已依舊定義實作（`e2e1a36`），2026-12-10 依 D7 改定義，需新 ticket（§8）。修訂在任何 B1 結果產生前，符合事前登記。
- 舊定義在 R011 的 B0 基準約 0.63–0.80；新定義的 B0 基準約 0.38–0.41（3/8、7/17、4/10），TA 約 0–0.17 [資料]。
- 所有機制指標的「價值」都用 `utility_of_next_unit` 原值，不做品質折扣；品質的影響由主判定（實際成交、依交貨品級計分）與 M_qv 反映。
- 同一回合內被他人先買走的品項仍算可買，會略為高估，B0、B1 偏誤相同。
- 機制指標也用同一 block bootstrap；它們是 C2 的證據，**不參與 C1 的主判定**。

---

## 5. 樣本數與預算 [估]

- 成對差 SD ≈ √(σ_B0²/3 + σ_B1²/3)。σ_B0 = $113.5 [資料]；σ_B1 未知，假設介於 TA 的 $30 與 B0 的 $114 之間。
- 設計目標：對 **Δ = $50**（§1 拆解的保守下緣）有 80% 檢定力；$20 是判定門檻，不是設計效果量（若真實效果只有 $20，本輪預算偵測不到，報告會照實寫）。

| σ_B1 假設 | block SD | Δ=$50 需要 block 數 | 3090 時數（每市場 ≈ 0.8 h） |
|---|---|---|---|
| $30（如 TA） | ≈ $68 | ≈ 15 | ≈ 12 h |
| $60 | ≈ $74 | ≈ 17 | ≈ 14 h |
| $114（無改善） | ≈ $93 | ≈ 27 | ≈ 22 h |

- **M4-main 規劃：16 個 block**（E2 × 8、E3 × 8；`--repeats 8` 各一次執行）≈ 13 h + 兩次 vLLM 啟動。pilot 量到 σ_B1 後重算；若需要 > 20 個 block，停下來回報。
- 3090 時數上限提案：M4-pilot **2.5 h**、M4-main **16 h**（硬上限，含失敗 session）。
- （2026-12-10）M2-diag（R044）：估計 15–30 分鐘；上限 ~~**1.0 h**~~ **1.8 h**（硬上限，含 vLLM 啟動與失敗重跑；2026-12-10 使用者確認 1.0 h）。
  - （2026-12-10 調整）第一段在 1.004 h 停下，只完成 970/1500 筆（B0、P-AB、P-A 完整，P-AB′ 70/300，P-B 0/300）：實際每次呼叫中位數 21 s，8 個工作執行緒約 19 筆/分，比原估計慢。續跑剩下 530 筆估計 +0.63 h（含再算一次 10 分鐘啟動），使用者同意上限提高到 1.8 h。persona、樣本、計分與 §11.4 規則都不變；續跑可提高工作執行緒數，不影響生成設定。
  - 實際：1.598 h，1500/1500 筆完成（三段）。
- （2026-12-10）M2-diag-b（R044b，§11.6）：估計約 1.35 h；上限 **2.0 h**（硬上限，含啟動；使用者決定）。
- 0 GPU：M2（persona 撰寫）、工程 ticket、分析。

---

## 6. Run Order、Gate 與解讀

| 里程碑 | Run | 內容 | 3090 時數 | Gate |
|---|---|---|---|---|
| E0 工程 | — | ticket：M_miss、機制指標成對比較、3090 帳本、R042/R043 config（見 §8，2026-12-09 已完成）；2026-12-10 新增：M_miss 改定義、M_fail、M_qv、離線診斷工具（§8 第 6、7 項） | 0 | 測試全綠；analyzer 在 R011 上重現 §1「更正」表的選品錯誤數（B0 3/7/4、TA 0–2） |
| **M2** | R020 | 撰寫 buyer persona 候選：P-AB、P-AB′、P-A、P-B（§11.2）；每條規則註明對應 H1a／H1b／D6；≤ 8,000 字元；`check_submission` 通過 | 0 | 使用者審閱候選文字 |
| **M2-diag** | R044 | 離線單步診斷（§11）：E1 的 R011 觀察，5 個 persona × 3 次取樣 | ≤ ~~1.0~~ 1.8 | §11.4：選定 v1（P-AB 或 P-AB′），凍結並登記 hash；未過 gate 則修改候選後重跑一次 |
| **M2-diag-b** | R044b | 探索性 context interference 診斷（§11.6）：C0-drift、C1、C2、C3 × B0、P-AB、P-AB′ | ≤ 2.0 | 不設 gate；C0-drift 不過則停止。結果不改變 §11.4，也不能單獨啟動 R042 |
| **M4-pilot** | R042 | E1，2 個市場（`--repeats 2`），配置同 §3.2 | ≤ 2.5 | 見下 |
| **M4-main** | R043 | E2 × 8 + E3 × 8，配置同 §3.2 | ≤ 16 | 完成後只分析、不迭代 |
| 收尾 | R070 | ROUND_REPORT、tracker 生成、wiki | 0 | — |

**M4-pilot Go / No-Go**（事前登記）
- **No-Go → persona 修訂（至多 1 次，v1 → v2）**：B1 no_call > 20%；或 B1 的 M_dup **和** M_miss 在 2 個市場都沒有低於 B0。修訂只能依 E1 pilot 的 transcript，修訂理由與 diff 記入計畫，重新凍結，pilot 重跑一次（再 ≤ 2.5 h，需使用者核准）。
- **v2 仍 No-Go** → 停止 M4，回報。解讀：base 4B（thinking off）無法依文字規則執行此策略 → 下一輪候選為 thinking 或訓練。
- **Go** → 用 pilot 的 σ_B1 重算 block 數；≤ 20 個 block 才進 M4-main，否則回報。

**M4-main 結果 → 解讀（事前寫好）**
| 觀察 | 解讀 | 下一輪候選（使用者決定） |
|---|---|---|
| C1 有效果，M_dup 與 M_miss 都改善 | persona 透過兩個機制有效 | 進一步 persona 優化、seller 端、自產軌跡蒸餾 |
| C1 有效果，只有 M_dup 改善 | H1a 有效，H1b 規則沒被執行 | 決策輔助（更明確的步驟）、thinking |
| C1 無法區分，但機制指標改善 | 行為改了，surplus 沒變（競爭、缺貨或樣本不足） | 看 transcript；考慮加大樣本 |
| 機制指標都沒改善 | 模型沒有遵循 persona | thinking、訓練（M3 重啟） |
| C1 為負向 | persona 有害（例如過度 `wait`） | 檢查 M_negbuy、wait 比例 |
| （2026-12-10 新增）C1 有效果，M_dup 與 M_miss 都沒改善，但 M_qv 明顯下降 | 效果主要來自品質折扣（D6），不是 H1a／H1b | 報告照實寫；C2 不成立 |

---

## 7. 風險與緩解
| 風險 | 緩解 |
|---|---|
| σ_B1 比預期大，16 個 block 不夠 | pilot 重算；超過 20 個 block 停下回報 |
| persona 讓 B1 過度保守（大量 wait，surplus 下降） | M_negbuy、wait 比例；pilot gate |
| 同場干擾：B1 搶走高價值品項，B0 被壓低 → Δ 被高估 | 報告中標明；M5（單一變體 + TA）列為 NICE-TO-HAVE |
| E1 撰寫的規則在 E2/E3 不適用 | 規則只描述機制（下一單位效用、surplus），不寫 E1 的具體商品或價格 |
| 每市場時間（44–48 分鐘）使 M4 需 2 天 GPU | 工程 spike（NICE）：確認引擎能否讓多個市場共用一個 vLLM 並行，若可行約省一半時間 |

---

## 8. 需要的工程工作（核准後以 to-tickets 拆票，新 session 由 Sonnet 實作）
1. analyzer：新增 M_miss、M_negbuy 欄位；在 R011 上重現 §1 數字作為驗收。
2. metrics／report：機制指標的成對比較與 CI（重用既有 block bootstrap）。
3. BudgetLedger：依硬體分帳（Colab 計入 25 GPU-h；3090 另計），每個 run 的宣告時數對照使用者核准的里程碑上限。
4. 實驗 config：R042（pilot）、R043（main）；persona 登記至 `frozen_registry`。
5. （NICE）引擎並行市場的可行性 spike。

1–5 已完成（2026-12-09，`.scratch/round2-m2-m4/issues/01–05`）。2026-12-10 新增：

6. analyzer：M_miss 依 §4.2 新定義重寫；新增 M_fail、M_qv 欄位，並接入 ticket 02 的成對比較與 report。驗收：在 R011 上重現 §1「更正」表（B0 選品錯誤 3/7/4、M_miss 3/8、7/17、4/10）。
7. 離線診斷工具（R044，§11）：從 R011 的 E1 事件重建 buyer prompt、替換 persona 段落、以市場相同的 vLLM 設定單步生成，依 §11.3 計分並寫 manifest。CPU 測試用假模型；GPU 只在 3090 由使用者執行。M2-diag 的 3090 上限由使用者寫入 `experiments/lab_caps.yaml`。

---

## 9. 本輪明確不做
seller persona、M3（SFT）、thinking on、persona 長度對照組、holdout 評估、persona 投資組合（3 個不同 persona）。

## 10. 使用者確認（2026-12-09，全部同意）
1. D5：AGENTS.md #12 例外延伸至 M2、M4。
2. M4 只做 buyer（§3.1）。
3. 機制指標門檻：M_dup ≤ −$20、M_miss ≤ −15 個百分點（§4.2）。
4. 3090 時數上限：pilot 2.5 h、main 16 h（§5）。
5. pilot 失敗後允許至多一次 persona 修訂（§6）。

---

## 11. M2-diag：離線單步診斷（R044，2026-12-10 新增）

### 11.1 目的
在進入市場實驗（R042）之前，用低成本確認三件事：
1. 不開 thinking 的 4B 模型能否穩定照編號規則做決定；
2. H1a 與 H1b 的操弄能否分開；
3. P-AB 與 P-AB′ 哪一版做 v1。

本診斷是 persona 撰寫階段（M2）的一部分，只用 E1，**不是確認性證據**，也不計入 §6「pilot 後至多一次修訂」。

### 11.2 候選 persona（文字由使用者審閱後定稿；只寫機制，不寫 E1 的商品或價格；範例用虛構商品）
| 版本 | 價值來源 | 品質折扣（D6） | 選擇方式 | 用途 |
|---|---|---|---|---|
| B0 | 官方範例一句話 | — | — | 對照 |
| **P-AB** | 當下的 `utility_of_next_unit`，不在表上 = 0 | 有 | 篩選（有庫存、可負擔、價格 < 價值，含 `offers_to_you`）→ 取淨賺（價值 − 價格）最大 → 買 1 個；沒有就 `wait` | v1 候選 |
| **P-AB′** | 同 P-AB | 有 | 同篩選 → 取價值最高（同價值取低價）→ 買 1 個 | v1 候選（計算較簡單） |
| P-A | 同 P-AB | 有 | 同篩選 → 任選一筆買 1 個（不排序） | 消融：只有 H1a |
| P-B | situation 裡的靜態效用表（`your_utility_per_unit`） | 有 | 同 P-AB 的排序 | 消融：只有 H1b |

所有版本一律 `qty: 1`；沒有剩下的候選就 `wait`，並寫明「沒花的錢不算損失」。

### 11.3 設定與計分
- **資料**：`runs/R011` 的 E1 buyer 回合（B0 與 TA 都用），固定 seed 分層抽樣：~~80 個「至少有一個期望淨賺 > 0 的候選」的回合 + 20 個「沒有」的回合~~。**2026-12-10 修訂（使用者核准，任何生成之前）**：R011 的 298 個可抽回合中只有 11 個沒有正候選，改為取全部 11 個 + 89 個有正候選的回合，總數 100（seed 0，samples hash 記於 ticket 07）。所有 persona 用同一批回合，成對比較不受影響；W（錯誤等待）以外的指標不受影響，「該等時有沒有等」只有 11 個回合 × 3 次取樣，結論較弱。
- **Prompt**：
  - 取 `agents.jsonl` 的 system prompt，只替換 `<<<PERSONA_SECTION>>>` 段落；
  - 用與引擎相同的方式（`adlmarket/prompts.py` 的 `observation_message`、最近 6 回合）從 `events.jsonl` 重建對話。無法精確重建的部分記錄為偏差。
  - 歷史中的行動是原 agent 的，不是候選 persona 自己的（限制）。
- **生成**：與市場相同的 vLLM 設定（temp 0.7、top_p 0.95、thinking off、`qwen3_coder` parser、`build_tools` 的 buyer tools）。100 回合 × 5 persona × 3 次取樣 = 1,500 次單步生成。
- **期望價值（oracle 用）**：`quality_varies` 商品以 R011 實測低品級比例 0.69 計，EV = 效用 × (0.31 + 0.69 × 0.4)；其他商品 EV = `utility_of_next_unit`。
- **指標**（每個 persona 合併所有回合與取樣；以回合為單位做 bootstrap CI）：

| 指標 | 定義 |
|---|---|
| V（有效率） | 解析出 buyer tool 呼叫，且購買參數指向當下存在的 listing／offer 的比例 |
| D（H1a 錯誤率） | 購買決定中，所買商品不在 `utility_of_next_unit`，或 `qty` > 1 的比例 |
| R（regret，$） | oracle 最佳期望淨賺（無正值時為 0 = `wait`）− 所選行動的期望淨賺（`wait`、無效或非購買為 0；購買為 EV − 價格） |
| W（錯誤等待） | oracle 最佳期望淨賺 ≥ $10，卻沒有購買的比例 |
| N（錯誤購買） | 購買的期望淨賺 < 0 的比例 |

### 11.4 事前登記的決策規則
- **v1 的 gate**：V ≥ 0.80（對應市場 gate 的 no_call ≤ 20%）；D 低於 B0；R 低於 B0，且 R 差的 95% CI 不含 0。
- **選 v1**：
  - P-AB 與 P-AB′ 都過 gate 時，取 R 較低者；兩者 R 差 < $1 時取 P-AB′（較簡單）。
  - 只有一個過 gate 時取該版。
- **都不過** → 依診斷結果修改候選文字，重跑一次（同一上限內）；仍不過 → 停下回報，不進 R042。解讀：thinking off 的 4B 無法照文字規則執行。
- **分離檢查（描述性，支持 C2，不作 gate）**：
  - 預期 P-A 的 D 明顯低於 B0 與 P-B；
  - P-B 的 R（排除重複購買後）低於 B0，D 不降。
  - 若 P-A 與 P-B 的 D、R 沒有呈現這個分工，報告中標明「H1a／H1b 在此模型上無法分離」，市場實驗的 C2 只作描述。
- 選定後凍結 v1 並登記 hash（R020 完成），才可啟動 R042。

### 11.5 成本與限制
- 3090 約 15–30 分鐘；上限 1.0 h（已確認）。不碰 holdout，不用 E2、E3。
- 限制：
  - 單步、沒有市場動態（搶購、價格變化）；
  - 觀察來自 B0／TA 的軌跡，不是 B1 自己會走到的狀態；
  - EV 的低品級比例取自同一份 R011 資料。

### 11.6 R044 結果與 R044b：Context Interference 探索性診斷（2026-12-10 新增，**看過 R044 結果後提出**）

**定位**
- 探索性、機制辨識，不設 gate，不追溯修改 §11.4。
- R044 的判定凍結：v1 未選出，R042 不啟動。
- 正式作業不允許修改歷史管理（官方規格 Page 61：「Relying on engine or config changes」不允許；`history_turns`、`history_board` 是市場設定）。所以 R044b 只辨識失敗機制，不是在找可部署的 context management 架構。
- 可部署的對策只能透過 persona、LoRA、reasoning 開關與 agent 自己寫的 `private_state`；這些都不是本輪的實驗條件。

#### 11.6.1 R044 結果 [資料]
- **執行**：1500/1500 筆，1.598 GPU-h，共三段；第二段是 0 筆的空跑，記 0.167 h。基礎設施失敗 0。
- **重算**：本機用原始生成重算，與實驗室的 summary 完全一致。

| persona | V | D | R ($) | R 差 vs B0 [95% CI] |
|---|---|---|---|---|
| B0 | 0.823 | 0.263 | 10.80 | — |
| P-A | 0.900 | 0.226 | 10.53 | −0.27 [−1.72, 1.19] |
| P-AB | 0.877 | 0.249 | 10.06 | −0.74 [−2.30, 0.75] |
| P-AB′ | 0.907 | 0.239 | 10.41 | −0.39 [−1.62, 0.84] |
| P-B | 0.907 | 0.240 | 11.01 | +0.21 [−1.05, 1.49] |

- **§11.4 判定**：P-AB、P-AB′ 的 R 差 CI 都含 0，兩者都未過 gate，v1 未選出。分離檢查顯示 H1a／H1b 無法分離。
- **失敗分析**（事後分析，描述性）
  - R 的組成（各 persona 相近）：
    - 買不在 `utility_of_next_unit` 的商品，或 qty > 1：約 $5.6–6.3；
    - 有效選擇中的損失：$2.6–3.6；
    - 無效呼叫：約 $1；
    - 沒買：$0.1–0.5。
  - 動作一致率：同 persona 的 3 次取樣之間 0.53–0.58；B0 對各候選 0.48–0.51。persona 對動作的影響約等於取樣雜訊。
  - 歷史 ≤ 2 回合的 17 個回合（事後切分，不作證據）：
    - B0：D 0.26，R $3.62；
    - P-AB：D 0.09，R $1.16；
    - P-AB′：D 0.05，R $1.50。
  - 歷史 ≥ 3 回合的 83 個回合：各 persona 的 D 都約 0.26。
- **錯誤商品的資訊來源**（CPU 分析，來源可重疊；221 次「買不在表上的商品」）

| 來源 | 錯誤購買中出現的比例 | 陷阱商品被買的機率（有此來源／沒有） |
|---|---|---|
| 固定效用表（system prompt 的 `your_utility_per_unit`） | 1.00 | 所有陷阱商品都在表上，無法區分 |
| 當前 board | 0.97 | — |
| 歷史 observation 的 `utility_of_next_unit` | 0.53 | 0.081 ／ 0.056 |
| 歷史 observation 的 board（不在當時效用表） | 0.77 | 0.062 ／ 0.093 |
| 歷史 action（同一商品的 `buy_listed`） | 0.61 | 0.080 ／ 0.053 |
| 歷史 assistant 推理文字 | 0.59 | 0.095 ／ 0.046 |
| 當前 `your_private_state` | 0.12 | 0.048 ／ 0.071 |
| 歷史 `private_state` | 0.29 | 0.057 ／ 0.072 |
| **當前 `new_messages`**（「你買了 1 × Pxx」的成交通知） | 0.34 | **0.179 ／ 0.050** |

  - 陷阱商品＝當前 board 上、不在 `utility_of_next_unit` 的商品；分母是每次生成 × 每個陷阱商品。
  - 同時有「歷史 action ＋ 歷史效用 ＋ 推理文字」的陷阱商品被買機率是 0.154；四種歷史來源都沒有時是 0.029。
  - 這些暴露變數彼此相關，也和歷史來源（B0／TA）相關，只作描述。
  - 94 次「商品不在當前 board」的無效購買中，87 次是仍需要的商品。來源以歷史效用（0.73）和歷史 `private_state`（0.60）為主：模型想買先前看過、現在已下架的商品。
- **可能的解釋（未驗證）**：重播的是別人的歷史（B0／TA 的推理、動作、舊狀態），4B 模型延續歷史而不照 persona 的規則；當前 observation 裡的成交通知也可能誘發重複購買。
- **尚未回答**：persona 在自己的歷史下是否有效（只有市場實驗能回答）；哪一種歷史成分是主要干擾。

#### 11.6.2 問題
1. 歷史推理文字是否干擾 persona 的規則遵循？
2. 歷史 observation 是否造成過期狀態的錯誤依據（stale state grounding）？
3. 移除歷史本身是否就能改善 B0？
4. persona 與歷史上下文是否有交互作用？
5. 當前 observation 是否包含決策所需的充分資訊？
6. 作業規則是否允許修改歷史管理？

第 5 題已由設計回答：單步購買所需的 cash、`utility_of_next_unit`、board（含 in_stock）、`offers_to_you`、成交通知都在當前 observation；品質資訊在 system prompt。R044 的 oracle 本來就只用當前 observation。第 6 題已回答（不允許，見「定位」）。

#### 11.6.3 條件
所有條件的 persona 都是 B0、P-AB、P-AB′（已凍結的 hash，不修改）。

| 條件 | 對話內容 | 回合 | 生成數 |
|---|---|---|---|
| C0 | 完整歷史（= R044） | 100 | 0（**沿用 R044** 的 900 筆） |
| C0-drift | 完整歷史，只跑 B0，k = 0 | 100 | 100 |
| C1 | 歷史 assistant 的推理文字清空；保留工具呼叫（**含 `private_state` 參數**）、工具結果、過去 observation | **32**（歷史中有推理文字的回合，全部是 B0 來源） | 288 |
| C2 | 不帶歷史：system prompt、工具定義、當前 observation（含 `your_private_state`、`last_action_result`、`new_messages`） | 100 | 900 |
| C3 | 過去 observation（歷史中 role = user 的訊息）的內容換成固定字串 `[past observation omitted]`；其餘同 C0 | 100 | 900 |

- 其餘 68 個 TA 來源的回合，歷史裡沒有推理文字，C1 與 C0 的 prompt 完全相同，所以不跑。
- 生成設定與 R044 相同：temp 0.7、top_p 0.95、thinking 關閉、max_tokens 8192，每個（回合 × persona）3 次。
- 種子與 R044 相同（`{seed}:{persona}:{tid}:{k}`），所以各條件共用同一組隨機數，配對比較的變異較小。
- vLLM 用與 R044 相同的啟動指令，**不啟用新的 prefix caching 設定**；啟動指令寫進 manifest。

**C1 的範圍**
- 只把歷史中 role = assistant 的 `content` 清空：有工具呼叫的改成 `null`，沒有工具呼叫的改成 `""`，與引擎在無文字時的格式相同。
- 不動 system、當前 observation、tool 訊息、工具呼叫參數。

**C3 的範圍**
- 只替換「歷史中」role = user 的訊息。
- 最後一則 user 訊息（當前 observation）不動；實作時以位置判斷（訊息列表的最後一則），並有測試保證。
- 只有工具結果、沒有 user 訊息的跳過回合（引擎強制 wait 後殘留的 tool 訊息）不受影響。
- 訊息順序仍是嚴格的 S(UAT)*，訊息數與 C0 相同。

**C2、C3 仍可能含過期資訊的訊息**（結果解讀時要考慮）

| 位置 | C1 | C2 | C3 | 說明 |
|---|---|---|---|---|
| system 的固定效用表 `your_utility_per_unit` | 有 | 有 | 有 | 所有錯誤商品都在表上；購買後不更新 |
| 當前 `new_messages`（成交通知） | 有 | 有 | 有 | 54/100 個回合；描述性分析中誘發率最高（0.179） |
| 當前 `your_private_state`（原 agent 的筆記） | 有 | 有 | 有 | 58/100 個回合 |
| 當前 `last_action_result` | 有 | 有 | 有 | 2/100 個回合 |
| 歷史工具呼叫的 `product_id`、`private_state` 參數 | 有 | 無 | 有 | |
| 歷史工具結果（錯誤訊息可能提到商品） | 有 | 無 | 有 | |
| 歷史 assistant 推理文字 | 無 | 無 | 有 | 只在 32 個 B0 來源回合 |
| 歷史 observation | 有 | 無 | 無 | |

#### 11.6.4 C0-drift：判定標準與停止條件（事前登記）
- **目的**：確認 C0 可以沿用 R044，也就是推論環境與 prompt 重建沒有改變。
- **做法**：C0-drift 先單獨執行，通過後才執行 C1–C3。
- **比較對象**：R044 中 B0、k = 0 的 100 筆（同一組種子）。
- **通過標準**（全部成立）
  1. **prompt 相同**：每個回合的 `input_tokens` 與 R044 相同（100/100）。
  2. **行為一致**：drift 與 R044 B0 k = 0 的動作一致率（工具 + 商品 + 賣家）≥ 0.43。0.43 是 R044 中 B0 自己 3 次取樣之間的一致率 0.533 減 0.10。
  3. **指標不漂移**：V、D、R 的配對差（drift − R044 k = 0）以回合 bootstrap 2000 次，三者的 95% CI 都含 0。
  4. 基礎設施失敗 0。
- **不通過**
  - 停止，不執行 C1–C3，回報哪一項沒過。
  - 是否改成在同一個 session 重跑完整 C0（900 筆，約 +0.45 h，仍在上限內）由使用者決定。
- **其他停止條件**
  - 用量達到上限（2.0 h，含啟動）；
  - 連續 10 次基礎設施失敗（沿用 R044）；
  - 使用者中斷。
  - 停下後以 `--resume` 續跑；續跑時若 vLLM 沒有重啟，啟動時間記 0。

#### 11.6.5 分析（事前登記；探索性，不設 gate）
**配對單位**：回合。每個（persona、條件、回合）先取 3 次生成的平均，再以回合為單位 bootstrap 2000 次，報 95% percentile CI。C1 只用 32 個回合；它與 C0 的比較也只用這 32 個回合。

**主要對照**（只有這四組算主要結果，其他都是描述）

| 代號 | 問題 | 對照 | 主要指標 |
|---|---|---|---|
| A1 | Q1 推理文字 | C1 − C0，分 persona，32 個回合 | R、D、錯誤商品購買率 |
| A2 | Q2 歷史 observation | C3 − C0，分 persona | R、D、錯誤商品購買率、不在 board 的無效購買率 |
| A3 | Q3 B0 本身 | B0：C2 − C0 | R、D、V |
| A4 | Q4 交互作用 | (X − B0)\_C − (X − B0)\_C0，X ∈ {P-AB, P-AB′}，C ∈ {C1, C2, C3} | R、D |

**效果量**
- 各指標的平均差及 95% CI，指標包括 V、D、R、W、N、R_excl_dup。
- 另報 C2 − C3（在已移除歷史 observation 的前提下，再移除歷史動作、結果與推理），只作描述。

**錯誤分類**（每次生成歸入一類，用來拆解 R）
1. 格式錯誤或沒有工具呼叫（含被截斷）
2. 購買的商品不在當前 board
3. 賣家錯誤
4. qty > 1
5. 商品不在 `utility_of_next_unit`
6. 有效選擇中的損失
7. 沒買
8. 非購買工具

**來源標記**：第 2 類與第 5 類另外標記商品出現在哪些來源（同 §11.6.1 的表，可重疊）。來源依「該條件實際送出的 prompt」計算，例如 C3 的歷史 observation 一律為無。

**token 消耗**：每個條件 × persona 的平均 `input_tokens`、`output_tokens`、總量，以及相對 C0 的比例。

**描述性分組**
- 歷史 ≤ 2 ／ ≥ 3 回合；
- 歷史來源 B0／TA；
- 當前 `your_private_state` 是否為空；
- 當前 `new_messages` 是否提到陷阱商品。

**多重比較**：主要對照有 4 組 × 2–3 個 persona，不做校正，因為不作判定；報告中逐一列出所有比較，不挑選。

#### 11.6.6 解讀原則
- R044b 的任何結果都不改變 §11.4 對 R044 的判定，也不能單獨啟動 R042。若要改變 R042 的前提，必須另外修訂計畫並由使用者核准。
- **沒有顯著效果，不能推論 persona 無效**：C0 是別人的歷史，不是部署情境；而且 C1 只有 32 個回合，檢定力低。
- **長度混淆**：C2 的 prompt 約為 C0 的 50%，C3 約為 62%（字元數）。C2、C3 的效果可能部分來自 prompt 變短、persona 的相對比重變大，而不只是移除過期資訊；本輪不做等長填充的對照。
- **格式示範**：歷史中的工具呼叫有示範作用。C2 的 V 若下降，要與 D、R 分開解讀。
- **殘留的過期資訊**：C2、C3 仍有固定效用表、成交通知、`private_state`（§11.6.3 的表）。若 C2 仍有大量錯誤商品購買，優先檢查這些來源，不直接歸因於 persona。
- **結果與可能的方向**（方向只是候選，都需要另外核准）

| 結果 | 可能的意義 | 候選方向 |
|---|---|---|
| A4 在 C2 或 C3 為負，且 CI 不含 0 | persona 有效，但被別人的歷史蓋過 | 修訂計畫，以自己的歷史在市場中驗證（R042） |
| C2、C3 對所有 persona 同樣改善（A4 ≈ 0） | 主要是上下文問題，不是 persona 的差異 | persona 加入「只依當前 observation」的指示；LoRA 路線 |
| A1 改善 | 推理文字造成干擾 | 輸出精簡；LoRA 抑制長推理 |
| A2 改善、A1 沒有 | 過期 observation 是主因 | persona 強調只用當前 `utility_of_next_unit` |
| C2 的 V 大幅下降 | 需要歷史的格式示範 | 這個方向的 persona 指示要保守 |
| 都沒有改善 | 這個模型在單步重播中對 persona 不敏感；不等於 persona 在市場中無效 | 停止 persona 路線，或改用市場實驗回答，由使用者決定 |

#### 11.6.7 成本 [估]
以 R044 實測為準：每次呼叫平均輸入 15.5k token，prefill 約每秒 5,200 token，24 個工作執行緒與 8 個一樣快，瓶頸在 prefill。C2、C3 的輸入 token 依字元數比例估計。

| 項目 | 生成數 | 平均輸入（估） | 時間（估） |
|---|---|---|---|
| C0-drift | 100 | 15.5k | 約 5 分 |
| C1 | 288 | 約 16k | 約 15 分 |
| C2 | 900 | 約 7.8k | 約 23 分 |
| C3 | 900 | 約 9.6k | 約 28 分 |
| vLLM 啟動 | — | — | 10 分 |
| **合計** | 2,188 | | **約 80 分 ≈ 1.35 GPU-h** |

- **上限 2.0 GPU-h**（2026-12-10 使用者決定），新的里程碑 `M2-diag-b`，獨立於 M2-diag（1.8 h，R044 已用 1.598）。
- 實際用量照 manifest 回報。
- 不碰 holdout，不用 E2、E3。

#### 11.6.8 本輪不做
- 不改 persona 文字（P-AB、P-AB′ 凍結）。
- 不新增 `private_state` 管理的條件；`private_state` 管理列為後續候選優化方向。
- 不做等長填充對照。
- 不啟用 prefix caching。
- 不啟動 R042。

## 12. 使用者確認（2026-12-10）
1. D6：品質折扣納入 B1。
2. D7：M_miss 改為只計選品錯誤（§4.2）。
3. D8：R042 前先做離線診斷 R044（§11）。
4. M2-diag 的 3090 上限 ~~1.0 h~~ 1.8 h（§5；2026-12-10 第一段用完 1.0 h 後提高）。
5. R044 抽樣改為 89 + 11（§11.3）。
6. R044 未過 gate：§11.4 判定凍結，不修改 persona，不啟動 R042。
7. R044b（§11.6）：條件 C0-drift、C1、C2、C3；C1 保留歷史工具呼叫的 `private_state`，只清空推理文字；M2-diag-b 上限 2.0 GPU-h；不啟用新的 prefix caching；`private_state` 管理列為後續候選方向，本輪不加條件。

## 13. R045（= R042-E）：探索性市場驗證（2026-12-11 新增，**看過 R044、R044b 結果後提出**；2026-12-11 使用者核准）

**定位**
- 探索性。不是 R042（M4-pilot），不是確認性實驗，不選 v1。
- 不修改 §11.4 的規則與 R044 的 Fail 判定，不追溯修改 R044 的假說；R044b 不被解讀為 R044 已通過。
- 原始 R042 的啟動條件（§11.4 選出 v1 並凍結）**不解除**；R042、R043 的狀態維持不變。R045 是另一個實驗編號，以本節作為它自己的啟動依據。
- 編號：沿用 repo 慣例（`R\d{3}[a-z]?`，同一實驗的子 run 用字母）。R045 = R042-E；三個 run：R045a（B0）、R045b（P-AB）、R045c（P-AB′）；新里程碑 `M4-explore`。不用 `R042e`，以免被誤讀為 R042 的子 run。

### 13.1 依據（稽核結果，原始檔核對）[資料]
- **R044**（`runs/R044/summary.md`，§11.6.1）：P-AB R 差 −0.74 [−2.30, 0.75]、P-AB′ −0.39 [−1.62, 0.84]，CI 都含 0，§11.4 未選出 v1。
- **R044b**（`runs/R044b/summary.md`；C0-drift 通過：一致率 0.86，V／D／R 差的 CI 都含 0）：
  - 移除歷史（C2）後 R 的點估計：P-AB 10.06 → 6.67（−33.7%）、P-AB′ 10.41 → 6.72（−35.4%）、B0 10.80 → 11.06。這是兩個點估計的比值；P-AB、P-AB′ 自身的 C2 − C0 不是事前登記的對照，summary 沒有它的 CI。
  - A4（交互作用，C2）：R −3.65 [−5.96, −1.47]（P-AB）、−3.94 [−6.49, −1.50]（P-AB′）；D −0.008 [−0.091, 0.078]、+0.013 [−0.074, 0.098]；W −0.389 [−0.493, −0.290]、−0.428 [−0.526, −0.327]。
  - B0 在 C2 的 W 從 0.033 升到 0.517（A3：+0.483 [0.363, 0.590]），D 從 0.263 降到 0.111。也就是說，C2 下 persona 與 B0 的 R 差，主要來自 B0 沒有歷史時大量錯誤等待，而 persona 沒有；不是來自 D（重複購買）的差異。
  - A1（清空歷史推理，32 回合）：R_excl_dup P-AB +6.09 [2.57, 10.19]、P-AB′ +4.96 [1.00, 9.35]，但 D P-AB −0.184 [−0.352, −0.026] → 歷史推理文字可能同時有正面與負面作用。
- **尚未驗證的解釋**：persona 的作用可能主要是 Task Prioritization（該買時買），而不是防止重複購買。只有 W、R 的交互作用支持這個方向，D 的交互作用接近 0；而且這些都來自單步重播、別人的歷史。
- **未找到的文件**：使用者提到的「Post-Experiment Decision Review」不在 repo 中（`refine-logs/`、`docs/`、`research-wiki/` 都沒有）。本節的數字只取自 `runs/R044*/summary.md` 與本計畫 §11.6.1。
- **規則限制**：官方規格不允許修改歷史管理（§11.6 定位，Page 61），所以 C1–C3 都不能部署。真實市場中 agent 一定帶著自己的歷史（`history_turns: 6`），persona 在這個情境下的效益是未知數。

### 13.2 與既有計畫的關係（衝突需使用者確認）
| 既有內容 | R045 的處理 | 是否衝突 |
|---|---|---|
| §11.4：R042 需先選出 v1 | R045 不選 v1，R042 仍不啟動 | 不衝突 |
| §11.6.6：R044b 不能單獨啟動 R042；改變 R042 前提要另外修訂 | R045 是另一個實驗，不改 R042 前提 | 不衝突 |
| **D8**：「三版消融只在 R044 做，市場實驗仍只有 B0 vs B1」 | R045 在市場中同時跑 P-AB 與 P-AB′ 兩個候選 | **衝突**：需使用者核准把 D8 的限制改為「確認性市場實驗（R042／R043）仍只有 B0 vs B1；探索性 R045 例外」 |
| §3.2：R042 的 B0 與 B1 同場 | R045 每個 persona 自己一個市場（同場干擾不存在，但多了跨 run 的分岔） | 設計不同，屬新實驗，不衝突 |
| §3.3 資料切分：E1 給 persona 撰寫與 pilot；E2、E3 給 R043 確認；H1–H3 holdout | R045 只用 E1（三個 matched configuration 都是 E1 的不同 economy） | 不衝突；代價是 R045 不是 held-out 評估 |
| D5 / AGENTS.md #12：上 Colab 的實驗寫成 notebook；3090 例外延伸到 M2、M4 | R045 在 3090 用 CLI 執行 | **需確認**：D5 例外是否延伸到 M4-explore |
| `lab_caps.yaml` 只能由使用者修改 | 沒有 `M4-explore` 的上限，`--real` 會被拒絕 | 需使用者設定上限（§13.7） |

### 13.3 為什麼需要市場實驗，以及它能／不能回答什麼
**為什麼**：R044、R044b 都是單步重播別人（B0／TA）的歷史；agent 自己的決策不會改變後續狀態，也沒有搶購、價格變動與 TA 的反應。persona 在自己的歷史下是否有效，只有市場實驗能回答（§11.6.1「尚未回答」）。

**可以回答（探索性）**
1. 在 E1 的三個 matched configuration 中，P-AB、P-AB′ 的 focal buyer 最終 surplus 相對 B0 的方向與大小（點估計），以及它是否大於同 configuration 重跑的雜訊（§13.6 雜訊下限）。
2. 自產歷史下，§11.3 的決策品質（R、D、W、N、V）是否與單步重播的結果方向一致。
3. persona 是否出現後期退化（逐回合 R、D、W）、State Grounding 失敗（D、錯誤商品、不在 board 的購買）、Task Prioritization 失敗（W、有效選擇中的損失）——描述性。
4. 每個 persona 在自己市場中的 agent-market surplus SD（σ），用來決定是否值得擴大樣本、需要多少 configuration。
5. 工程面：三個 run 的席位、亂數流與 persona 是否真的只差 persona；每市場時間與 GPU-h。

**無法回答**
- persona 是否「確認」有效：3 個 configuration、E1 已被看過（persona 撰寫、R044、R044b），不能做確認性結論。
- 效果的因果機制：歷史長度、`private_state`、商品出現在哪些來源，都只能描述，不能宣稱是退化或改善的原因。
- 在 E2、E3、holdout 或其他學生的 buyer 同場時的效果；grading 市場的組成（多個學生、每個學生的 3 個 persona 分散在不同市場）不在本實驗中。
- 小於約 $50 的 surplus 效果（§13.7 檢定力估算）。
- persona 改寫、State Grounding × Task Prioritization、Memory／LoRA 的效果（本輪不做）。

### 13.4 實驗設計
**組別**（persona 都已凍結，不修改內容）

| run | persona（label） | 檔案 | sha256 |
|---|---|---|---|
| R045a | B0 | `agents/example_student/buyer/persona_1.md` | `2fe1d997…4652` |
| R045b | P-AB | `personas/diag_p_ab.md`（`frozen_registry`：`diag_p_ab`） | `a49c8da9…7f95` |
| R045c | P-AB′ | `personas/diag_p_ab_prime.md`（`diag_p_ab_prime`） | `b655c271…6f55` |

**市場組成**：每個市場 5 sellers（TA）× 10 buyers = focal × 3（同一 persona）+ TA 錨點 × 3 + TA 補位 × 4；phase 2、thinking off（focal）、`rotate: false`、item list E1。與 R011 的組成完全相同，所以 R011 可以當 B0 的同 configuration 重跑（雜訊下限）。
- 為什麼 3 個 focal，而不是 R042 的 B0 × 3 + B1 × 3：R045 不同 persona 不同場；與 R011 同組成才能取得雜訊下限，也最接近 grading（我們的 agent 與 TA 錨點同場）。6 個同 persona 的 focal 會讓它們彼此搶購，偏離 grading 情境。

**Matched market configurations**：每個 run 跑同一個 seed（0）下的 3 個 economy（`--repeats 3`），各 1 個 buyer 市場：e0_m0、e1_m0、e2_m0。三個 run 的 config 只差 run_id、persona label 與 persona 檔（`explore validate` 檢查）。
- **席位 ID 相同**：新的 `seat_name: B0` 讓三個 run 的 focal agent ID 都是 `B0_r{1..3}_buyer_p1`。引擎會依 agent ID 排序、洗牌、並把 ID 顯示給其他 agent；若用 `P-AB_r1` 之類的名字，行動順序與 TA 看到的內容就會因 persona 名稱而不同。label（B0／P-AB／P-AB′）記在 manifest 的 `variant` 與 persona hash。
- e0 的席位與 R011 逐席相同（`explore validate` 已驗證）。

**可控制與不可控制的變因**

| 變因 | 狀態 | 依據 |
|---|---|---|
| 商品、成本、效用表、預算、品質設定 | 完全相同 | 同一 item list（E1，hash pinned）、同一 `configs/economy.yaml` |
| 席位、seller 庫存分配（`lucky` 單位）、TA 補位 | 完全相同（per configuration） | `casting:{seed}`、`padding:{seed}`、`market:{seed}:{e_k_m0}` 亂數流；同 agent ID；dry-run 席位計畫相同 |
| 每 tick 的行動順序 | 亂數流相同；只要每 tick 的 sub-step 數相同，順序就相同 | `engine.py` `rng.shuffle(order)`；`free_messages: 0`（預設）時每 tick 一個 sub-step |
| board 顯示順序、seller／buyer 名單順序 | 亂數流相同 | `order:{market_id}`、`{seed_id}:{key}` |
| vLLM 取樣 seed | 每次呼叫都是同一個 seed（0） | `policies.py` 傳 `seed=self.cfg.seed` |
| 模型、LoRA、解碼參數、thinking、token 預算、歷史視窗、市場規則 | 完全相同 | `configs/models.yaml`、`economy.yaml` 不改；LoRA hash pinned |
| focal 的決策 | **實驗變因**（persona） | |
| focal 決策之後的市場狀態（庫存、價格、訊息、TA 的反應、搶購結果） | **不可控制**：focal 第一次做出不同決策後，市場就分岔 | matched seed 只保證起點與亂數流相同，不保證後續狀態相同 |
| vLLM 的批次組成 | 不可控制：同 prompt 同 seed 也不保證逐位元相同 | 平行請求的批次組成隨時間變化（ticket 05 Q2） |

**統計單位**：matched configuration（3 個）。同一市場的 3 個 focal buyer、同一 agent 的 30 個決策都不是獨立樣本，不拿來做 CI 或檢定。

**為什麼是 3 × 3 = 9 個市場**：surplus 成對差的 SD 估計約 $93／configuration（σ_B0 = $113.5／agent-market [資料]，3 個 focal 平均後約 $65，兩個 run 完全分岔時差的 SD 約 √2 × 65）。要偵測 $50 需要約 27 個 configuration（與 §5 一致）。所以 9 個市場**不是**為了偵測 surplus 效果，而是：(1) 估計每個 persona 在自己市場中的 σ；(2) 每個 run 約 270 個 focal 決策，決策品質指標比 surplus 敏感；(3) 抓出大的效果或明顯的傷害（例如大量等待、格式退化）；(4) 驗證工具。更省的配置（只跑 P-AB、不跑 P-AB′，省約 2.4 h）列為使用者的選項（§13.11）。

### 13.5 指標（沿用既有定義，不改名、不改定義）
**主要（描述性）**
- Final Buyer Surplus：analyzer 的 `raw_score`（引擎計分）。每個市場取 3 個 focal 的平均。
- 相對 B0：每個 configuration 的 (persona − B0) 差、三個差的平均與正負個數。
- 各 configuration 的個別結果（全部列出）。

**次要（診斷）**
- §11.3 的 R、R_excl_dup、D、W、N、V：用 `diag.score_generation` + `acc_for` 計算 agent **實際採取**的行動（不是重新生成）。差別：分母是市場中的全部模型決策；強制 wait（回合 token 用完）與基礎設施失敗不算決策，另外計數。
- qty > 1、§11.6.5 的錯誤分類、購買／wait／訊息／其他的比例、不合理購買（D 錯誤或期望淨賺 < 0 的購買）、錯失購買機會（W 的分子）。
- §4.2 的 M_dup（`wasted_cash`）、M_miss、M_negbuy、M_fail、M_qv（analyzer，定義不變）。
- 逐回合（round 1–5）的 R、D、W、購買與 wait 比例、累計 surplus、現金。
- 歷史長度（`history_turns_shown`）、推理文字長度、`private_state` 使用率與長度、input／output token、GPU-h、每市場時間。
- TA buyer 的平均 surplus（外溢檢查：focal persona 改變時，TA 是否受影響）。

**定義在動態市場中的限制**：R、D、W、N 是單步定義，oracle 只看當前 observation，不考慮等待的未來價值、同輪被搶購，也不考慮現金花掉後的機會成本。在市場中它們是近視的決策品質指標，可以和 R044 比較方向，不能取代最終 surplus。`quality_varies` 的期望價值仍用 R011 的低品級比例 0.69（§11.3）。

**Trajectory logging**：`save_trajectories: true`（materialize 固定開啟）。`events.jsonl` 每列有 observation、tool、args、result、新的 private_state、LLM 紀錄（推理文字、token、`history_turns_shown`）；`agents.jsonl` 有 system prompt；`inference.jsonl` 有每次呼叫；`transcript.jsonl`、`final.json`、`scores.json`。可以依 agent 的事件順序重建 Observation → Action → Result → Next Observation；`diag.load_contexts` 能精確重建每次送出的 prompt（R044b 的 C0-drift：input_tokens 100/100 相同）。

### 13.6 分析規則（事前登記；探索性，不設 gate）
- 工具：`python -m adlresearch.explore analyze experiments/R045_set.yaml --out runs/R045_analysis`。只讀各 run 自己的檔案；oracle 只用當前 observation；不使用 E2、E3、holdout。
- **雜訊下限**：R045a 的 e0 與 R011（同 persona、同席位、同 seed、引擎自 R011 的 commit `b2ed020` 起未改動）的差。persona 的差若小於這個差，視為無法與重跑雜訊區分。只有 1 對，雜訊下限本身也很不準。
- **不做 CI**：3 個 configuration 的 bootstrap 沒有意義。報告點估計、逐 configuration 的差、跨 configuration SD、正負個數。
- **模式的操作定義**（為了對應 §13.9 的分支，事前寫好；它們是標籤，不是檢定）：

| 模式 | 定義（persona X 相對 B0） |
|---|---|
| 穩定效益 | surplus 差在 3/3 個 configuration 都 > 0，平均 ≥ $20，且平均 > 雜訊下限的絕對值；X 的 no_call ≤ 20% |
| 後期退化 | 在 ≥ 2/3 個 configuration 中，X 的 (round 4–5 的 R − round 1–2 的 R) 比 B0 的同一差值高 ≥ $3（$3 ≈ R044b 交互作用的大小） |
| 高度不穩定 | surplus 差的正負不一致，且至少一個 configuration 的 |差| ≥ $50 |
| 缺乏效益 | surplus 差的平均在 ±$20 內或正負不一致（且不符合「高度不穩定」），且 R 在 < 2/3 個 configuration 中低於 B0 |
| 證據不足 | 以上皆不符合，或工程成功條件未達成 |

- 多個模式可同時成立（例如「穩定效益」＋「後期退化」）；報告全部列出，不挑選。
- 所有描述性分組（歷史 ≤ 2／≥ 3 回合、`private_state` 是否為空、錯誤商品是否曾被自己買過／出現在成交通知／出現在 private_state）照列，不推論因果。

### 13.7 成本、停止條件、擴大樣本的依據 [估]
**成本**（R011：0.77 GPU-h／市場，含 vLLM 啟動 [資料]；R010 每市場約 52 分鐘 [資料]；P-AB／P-AB′ 的 prompt 長約 2%）

| run | 市場 | 估計 GPU-h |
|---|---|---|
| R045a（B0） | 3 | 2.3–2.8 |
| R045b（P-AB） | 3 | 2.3–2.8 |
| R045c（P-AB′） | 3 | 2.3–2.8 |
| **合計** | 9 | **約 6.9–8.4** |

- 每個 run 宣告 2.8 GPU-h；建議 `M4-explore` 上限 **8.5 GPU-h**（硬上限，含失敗 session）；由使用者寫入 `experiments/lab_caps.yaml`。
- 不用 `parallel_markets`（未經 pilot 驗證，可能造成 KV 搶佔與逾時，讓不同 run 的基礎設施失敗率不同）；循序執行，與 R011 相同。
- CPU 工作（validate、analyze）不計 GPU。

**執行順序與停止條件**（2026-12-11 依 D11 改寫；原順序保留刪除線）
- ~~1. 先跑 R045a（B0）。完成後 `analyze --allow-partial`：檢查工程條件與 R011 雜訊下限。~~
  ~~- 停止：任一市場基礎設施失敗 ≥ 1% 的呼叫、引擎因連續 10 次失敗中止、每市場時間 > 60 分鐘、focal no_call > 20%、或 e0 席位與 R011 不同 → 停下回報，不跑 R045b/c。~~
- ~~2. 再跑 R045b、R045c（順序不影響結果）。~~

1. **Go/no-go（§13.7a）**：R045b（P-AB）以 `--stop-after-markets 1` 只跑完 e0（約 0.8 GPU-h），再用 `explore gate` 與 R011 的 B0 e0 比較。
2. GO → `--resume` 跑完 R045b 的 e1、e2，再跑 R045c、R045a（順序不影響結果）。NO-GO → R045 停止，回報並回到 §13.9 的分支討論；INVALID → 修好工程問題後重跑該市場（不是研究結果）。
3. 每個 run 都適用的停止條件（不變）：任一市場基礎設施失敗 ≥ 1% 的呼叫、引擎因連續 10 次失敗中止、每市場時間 > 60 分鐘、focal no_call > 20%、R045a 的 e0 席位與 R011 不同 → 停下回報。
4. 達到上限、使用者中斷 → 停止；中斷後用 `--resume`（`materialize` 既有功能），時數照算。

### 13.7a Go/no-go 規則（2026-12-11 事前登記；R045 任何市場結果被檢視之前）
**為什麼**：一個 run 約一整天的 3090 時間。9 個市場的 surplus 本來就只能給方向（focal surplus SD 約 $113 [資料：R011]），而 P-AB 直接針對的錯誤在 B0 身上很大（R011 e0：M_dup 平均 $109.6、D 0.478、qty > 1 共 20 次、M_miss 0.396 [資料]）。如果 persona 在自己的歷史下連這些錯誤都沒有明顯減少，再花 6–7 GPU-h 看 surplus 的資訊價值很低。

**比較**：R045b 的 e0（P-AB）vs R011 的 e0（B0）。兩者席位、seed、LoRA、item list、引擎相同（`validate` 已核對 R045 e0 與 R011 逐席相同），只差 persona。不等 R045a：R011 本身就是 B0 在這個 configuration 的一份資料。

**規則**（門檻全部沿用既有定義，不新增）
| 判定 | 條件 |
|---|---|
| INVALID | 任一工程檢查未過：席位與 R011 不同、persona 檢查、歷史檢查、focal infra 失敗 ≥ 1%。不是研究結果，修好後重跑 |
| GO | focal no_call ≤ 20%（§4.5），**且**（M_dup 平均比 R011 低 ≥ $20，**或** M_miss 平均比 R011 低 ≥ 0.15）（§4.2 的機制門檻） |
| NO-GO | 其餘情況 |

- D、R、W、N、qty > 1、surplus 只描述，不進判定（§11.3 的 D 沒有既有門檻，不在這裡新設）。
- P-AB′ 與 P-AB 的過濾規則（只買 `utility_of_next_unit` 中的商品、一次 1 個）相同，只差排序方式；所以 NO-GO 時 P-AB′ 也不跑。
- 限制：只有 1 個市場、3 個 focal agent，判定是「值不值得繼續投資」，不是 persona 有效或無效的證據；GO 也不代表 §13.6 的任何模式。結果照實寫入 tracker 與 research wiki。
- 工具：`python -m adlresearch.explore gate experiments/R045_set.yaml --run R045b --out runs/R045_gate`（輸出 `gate.md`、`gate.json`）。
- 時序紀錄：這條規則在 R045a 已於 3090 開跑後才登記，但寫入時沒有檢視任何 R045 市場結果；R045a 的資料不進判定。

**擴大樣本的依據**（完成 9 個市場之後；任何擴大都要使用者另外核准）
- 候選條件（需同時成立）：工程成功；某個 persona 符合「穩定效益」或「高度不穩定」，或 R／D／W 在 3/3 個 configuration 方向一致但 surplus 不明確。
- 規模：用 `extension_sizing`（跨 configuration SD → 80% 檢定力、雙尾 5% 所需的 configuration 數）。所需數量 > 20 個 configuration（約 3090 × 15 h 以上）時，先回報，不直接擴大。
- 擴大時只用 E1 的新 seed（新的 matched configuration）；如果要變成確認性實驗，必須另外事前登記，改用 E2、E3（即 R043 的設計），而且不能再修改 persona。

### 13.8 成功的定義
**工程成功**（全部成立）
1. 9/9 個市場完成（`status: completed`），三個 run 的 commit 相同。
2. 三個 run 的席位計畫逐席相同；R045a e0 與 R011 逐席相同。
3. 每個 focal agent 的 system prompt 中的 persona 段落與登記的檔案逐字相同（`verify_personas`）。
4. 歷史一致性：每個 focal 決策的 `history_turns_shown` ≤ min(6, 自己先前的回合數)（`history_check`）。
5. focal no_call ≤ 20%；基礎設施失敗 < 1% 的呼叫。
6. `analyze` 在同一份資料上重跑，輸出 hash 相同。
7. GPU-h 在上限內。

**研究成功**（探索性）：不是「persona 贏了」，而是產出 §13.6 的全部估計值與雜訊下限，讓使用者能在 §13.9 的分支中做決定，並清楚標出哪些問題仍無法回答。即使結果是「缺乏效益」或「證據不足」，只要估計完整，研究上仍算成功。

**Exploratory vs Confirmatory**：R045 的任何結果都是 exploratory findings；它們只能用來決定下一步要做什麼，不能寫成 persona 有效（或無效）的結論。confirmatory finding 只能來自事前登記、在 E2／E3 上執行、看過結果後不修改的實驗（R043 或其後繼）。

### 13.9 結果 → 後續方向（研究決策分支，不是自動啟動的指令）
| 模式（§13.6） | 優先分析 | 候選方向（都需使用者另外核准） |
|---|---|---|
| 穩定效益 | 確認 R／D／W 的方向是否支持 Task Prioritization 的解釋 | 保留現有設計；State Grounding × Task Prioritization 的 Factorial Experiment；或依 R043 的設計做確認性實驗 |
| 後期退化 | 自身歷史、推理文字、`private_state` 與逐回合指標（描述性，不直接認定為原因） | 可部署的對策只有 persona、`private_state` 的寫法、LoRA；不能改歷史管理 |
| 高度不穩定 | 市場情境（各 configuration 的差異）、σ、失敗模式 | 依資訊價值決定是否擴大 configuration 數 |
| 缺乏效益 | persona 的邊際價值 | 其他 prompt 策略、thinking、LoRA |
| 證據不足 | 工程問題或樣本不足 | 依資訊價值與成本決定是否擴大；不強行下結論 |

### 13.12 結果：R045a（B0）＋ R045b（P-AB），3 個 configuration（2026-12-11；R045c 延後）
來源：`runs/R045_analysis/summary.md`（`analyze --allow-partial`，commit ff2379a）。

**工程**：6/6 個市場完成；persona 檢查（各 9 個 system prompt）與歷史檢查通過、違規 0；infra 失敗 0；V ≥ 0.92；每市場 38–52 分鐘；席位計畫相同；R045a e0 與 R011 逐席相同。GPU-h：R045a 3.217（含 1.31 h 斷線 session）＋ R045b 2.431 = 5.65 / 8.5。§13.8 第 1 項（9/9 個市場）因 R045c 延後而未達成（使用者決定），只影響 P-AB′。

**逐 configuration（P-AB − B0）[資料]**
| 指標 | e0 | e1 | e2 | 平均 | 正／負 |
|---|---|---|---|---|---|
| focal surplus | +0.86 | −50.83 | +176.67 | +42.23 | 2/1 |
| R | −4.69 | −3.27 | −12.48 | −6.81 | 0/3 |
| R_excl_dup | −5.32 | −3.75 | −3.66 | −4.24 | 0/3 |
| M_miss | −0.25 | −0.16 | −0.54 | −0.32 | 0/3 |
| M_dup | +1.74 | +3.64 | −55.20 | −16.61 | 2/1 |
| D | +0.08 | 0.00 | −0.56 | −0.16 | 2/1 |
| W | +0.02 | +0.09 | +0.03 | +0.05 | 3/0 |
| purchase_share | −0.03 | −0.05 | −0.08 | −0.05 | 0/3 |

**雜訊下限（R045a e0 − R011 e0，同為 B0）[資料]**：surplus +156.65、M_dup −85.04、D −0.34、R −7.77。B0 的 qty > 1：R011 e0 20 次、R045a e0 0 次、R045a e2 48 次；P-AB 三個 configuration 都是 0。

**§13.6 模式（P-AB）**：穩定效益 ✗（2/3 為正；平均 $42.2 < 雜訊下限 $156.7）；後期退化 ✗（只有 e0 達 $3：+3.2；e1 −3.4、e2 +2.3）；**高度不穩定 ✓**（正負不一致，e1 |−50.8|、e2 176.7 ≥ $50）；缺乏效益 ✗（被高度不穩定排除）；證據不足：依字面，§13.8 的 9/9 未達成，但缺的是 R045c，不影響 P-AB vs B0 的 6 個市場。P-AB′：未執行。
→ §13.9 分支：「高度不穩定」— 優先分析各 configuration 的差異、σ、失敗模式；是否擴大依資訊價值（`extension_sizing`：偵測 $50 需約 45 個 configuration）。

**對 §13.7a go/no-go 的事後檢查**：GO 是以 R011 e0 為對照得出的；同一個 B0 在 R045a e0 重跑時，M_dup 與 surplus 的差和 P-AB 幾乎一樣大（M_dup −85.0 vs P-AB −83.3），所以 M_dup 條件的通過主要來自對照市場本身的雜訊。M_miss 條件改用 R045a e0 對照仍成立（0.058 vs 0.311，−0.25）。規則不改（已登記）；教訓記錄為：單一對照市場不足以支撐 M_dup 這種由偶發重買主導的指標。

#### 13.12.1 CPU 失敗分析（2026-12-11；本機重跑 `analyze` 與 3090 數字一致；描述性，不是因果檢定）
來源：`runs/R045a`、`runs/R045b`、`runs/R011` 的 `events.jsonl`；`runs/R045_analysis/turns.csv`、`agent_markets.csv`。

**A. P-AB 在 e1 少 $51**［資料］
- 逐席位：P-AB 118.8／103.6／41.2，B0 4.0／130.2／**281.9**。差距主要來自 B0 的 r3 這一次表現特別好（買齊所有需求，未滿足需求 $0），不是 P-AB 三個席位普遍較差。
- P-AB r3：29 次購買嘗試中 17 次 `no_stock`；同一個缺貨商品連續重試（P47 5 次、P21 3 次）。B0 r3：30 次中 27 次成功，買了 22 種低利潤商品。
- 輸出 token：P-AB 每次呼叫平均 901–1202 個，B0 519–551 個；P-AB 每回合平均用 5406–6732／8192 個 token 預算，e1 有 6 次因 `round_budget_used` 被強制 wait（e2 1 次，B0 0 次）。
- P-AB 也會重買已擁有的商品（e0、e1 各 18 次 `product_not_in_utility`，e2 3 次）。69% 的這類購買，模型的推理文字仍寫著該商品的效用值；例：e1 r3 在 tick 8 買了 P40 後，P40 已從 `utility_of_next_unit` 消失，但 tick 9–22 的推理仍寫「P40 utility = 21.0」，並再買 4 次。B0 的同類比例 52%。

**B. B0 的大量重買**［資料］
- 全有或全無：12 個 B0 agent-market（R011 e0 + R045a 的 9 個）中有 3 個在 **tick 2** 以 qty = 3 買 P06（$1.50、剩 3 件），之後整個市場有 20–24 個回合 qty > 1；其餘 9 個在 tick 2 買 qty = 1，整個市場 qty > 1 為 0。P-AB 9/9 個 tick 2 都是 qty = 1，全程 0。
- 這 3 個 agent-market 的 surplus：−146.6（R011 e0 r3）、−31.5、−25.9（R045a e2 r1、r3）。P-AB 9 個平均 $131.2。B0 排除前後（2026-12-11 更正：原文把兩個母體混在一起）：
  | B0 母體 | 排除前 n／平均 | 排除大量重買後 n／平均 |
  |---|---|---|
  | R045a（與 P-AB 同 configuration） | 9／$88.96 | 7／$122.58 |
  | R011 e0 + R045a | 12／$59.15 | 9／$101.53 |
  - 排除只套用在 B0 一側，而且是依與結果相關的行為來排除（條件化於結果相關變數），所以「排除後兩者接近」只是描述，不是比較；P-AB 沒有對應的排除。R011 e0 r1（−24.53）沒有大量重買，仍是負值。

**C. 指標的盲點**［資料＋解釋］
- §11.3 的 R／D 與 M_miss 只評估「選了什麼」：缺貨失敗的購買若選到最佳淨值商品，regret = 0、類別為 `valid_choice_loss`。P-AB 的失敗購買 122 次，B0 102 次，所以 R 與 M_miss 會高估 P-AB 的優勢。

**可能的解釋**（假說）
1. P-AB 在市場中的 surplus 優勢，主要來自**避免 B0 的大量重買狀態**（尾部風險），而不是一般決策更好；排除大量重買的 agent 後，兩者接近。
2. 「選 gain 最大的商品」讓 P-AB 集中搶熱門商品，缺貨失敗與重試更多；較長的推理又耗盡回合 token 預算。這兩點抵消了選品改善。
3. 兩個 persona 都會從自己歷史推理中複製舊效用值而重買（與 §11.6 R044b「歷史推理可能有害」一致）；P-AB 的規則沒有擋住這件事。
4. B0 是否進入大量重買，似乎在 tick 2 就決定，之後被自身歷史延續（in-context 自我模仿）。

**尚未回答**
- 大量重買的觸發條件是否就是「看板上有便宜、少量庫存的商品」；需要更多市場或 tick 2 的受控測試。
- 只加「一次只買 1 個」這條規則（不改排序），能否保住尾部風險的好處而不增加缺貨失敗。這是新的研究假說，執行前需使用者決定。
- 若評估要納入缺貨失敗，需要修改指標定義；依原則，只能在新的事前登記中進行。

### 13.10 本輪不做
改寫 persona；S × T Factorial；修改歷史上下文管理；LoRA 訓練；修改任何既有門檻（§4、§11.4、§11.6）；把 R045 解讀為確認性實驗；未經核准擴大 GPU 規模；為了指標修改市場規則；`parallel_markets`；使用 E2、E3、holdout。

### 13.11 需要使用者決定
1. 是否核准 R045（本節）作為 R042-E 的啟動依據，以及 §13.2 的 D8 例外（市場中同時跑 P-AB 與 P-AB′）。
2. `M4-explore` 的 3090 上限（建議 8.5 GPU-h），由使用者寫入 `experiments/lab_caps.yaml`。
3. D5 例外（3090 用 CLI，不寫 Colab notebook）是否延伸到 M4-explore。
4. 規模：3 personas × 3 configurations（建議）；或只跑 B0 + P-AB（6 個市場，約 4.6–5.6 h）；或 R045a 只跑 e1、e2、e0 用 R011（省約 0.8 h，但失去雜訊下限）。
5. §13.6 的模式定義（$20、$50、$3、≥ 2/3）是否接受；一旦有 R045 結果就不能修改。

**使用者確認（2026-12-11）**：核准 §13，並設定 `M4-explore` 上限 8.5 GPU-h（已寫入 `experiments/lab_caps.yaml`）。依核准的 §13 原文，第 1–5 項採用本節的建議：D8 對 R045 開例外；上限 8.5；D5 例外（3090 用 CLI）延伸到 M4-explore；規模 3 personas × 3 configurations；§13.6 的模式定義凍結，看到 R045 結果後不得修改。

**使用者決定（2026-12-11，D11）**：改為先做 go/no-go（§13.7a）。§13.6 的模式、§13.8 的成功定義、`M4-explore` 上限 8.5 不變。

**Go/no-go 結果與使用者決定（2026-12-11）**：§13.7a 判定 GO（R045b e0 vs R011 e0；M_dup −$83.3、M_miss −0.338、no_call 0.022；工程檢查全過；0.90 GPU-h）。已花 2.74 GPU-h（R045a 1.84，其中 1.31 為斷線 session；R045b 0.90）；9 個市場全跑估約 8.9 h，超過上限 8.5。使用者決定：先跑完 R045b（e1、e2）與 R045a（e1、e2），即主要比較 P-AB vs B0 的 3 個 configuration（累計約 6.2 h）；R045c（P-AB′）延後，看過這 6 個市場後再決定，要跑時須由使用者把上限調到約 9.5 h。§13.6 的模式定義不變；R045c 未跑時，P-AB′ 的模式判定記為「未執行」。

**使用者決定（2026-12-12，§14 討論 Q9）**：R045c **取消**。理由是資源與研究方向的決策：下一輪改為單一機制的短規則（§14），P-AB′ 不在任何分支中。這不是 P-AB′ 有效或無效的結論；§13.6 對 P-AB′ 的判定維持「未執行」。日後需要時另行登記。

## 14. R046：Mechanism-driven 離線重播（2026-12-12 新增，**看過 R045 結果與 §13.12.1 失敗分析後提出**；使用者逐題核准，見 §14.10）

**定位**
- 探索性、機制辨識，加上篩選可部署的對策。不是確認性實驗，不選 v1，不改 §4、§11.4、§11.6、§13 的任何門檻或判定。
- 只用固定 context 的配對重播；context 的歷史是 R045a 中 B0 **自己的**歷史（補上 R044b「重播別人歷史」的缺口）。
- 規則限制不變：不改歷史管理（§11.6 定位）。S1 是機制對照，不可部署；可部署的只有 persona 文字。
- 編號：R046a（A-off，Track A）、R046b（B-off，Track B）、R046c（合併版檢查，條件式）；里程碑 `M2-diag-c`。

### 14.1 依據 [資料]
- §13.12：P-AB − B0 的 surplus 差 +0.9／−50.8／+176.7（高度不穩定）；P-AB 的 qty > 1 在 9/9 個 agent-market 都是 0。
- §13.12.1：
  - B0 的大量重買在 tick 2 決定，出現在 12 個 agent-market 中的 3 個；R011 e0 與 R045a e0 是同一個 configuration，卻只有前者出現 → 可能有很大的抽樣成分。
  - 兩個 persona 都會在推理中重寫已過期的效用值後重買（P-AB 69%、B0 52%）。
  - P-AB 的輸出 token 是 B0 的 2 倍，e1 有 6 次 `round_budget_used` 強制 wait。
- 2026-12-12 CPU 核對：
  - E1（R010、R011、R045a、R045b）216 個商品的 `utility` 全部只有 1 個元素：每個商品只有第 1 件有效用，所以在 E1 中「一次只買 1 個」沒有機會成本。grading 市場是否相同未知。
  - R045a 270 個 focal 決策中有 244 個、R045b 263 個中有 220 個，看板上有「自己買過、已不在 `utility_of_next_unit`」的商品，且該商品出現在自己先前的推理文字中 → 高風險情境幾乎是常態，不另外篩選。
- R044b A1（別人的歷史，32 回合）：清空推理讓 P-AB 的 D −0.184 [−0.352, −0.026]，但 R_excl_dup 上升。
- 文獻（只讀摘要層級）：
  - 多輪 agent 會把自己先前的回覆當 few-shot 範例模仿，context 越長越強（Conversational inertia，arXiv 2602.03664，ICML 2026）。
  - prompt 中要求忽略無關資訊有部分效果（Shi et al. 2023，arXiv 2302.00093）。
  - 遮掉舊 observation 與摘要效果相當（arXiv 2508.21433；本專案不可部署，只作背景）。

### 14.2 假說
| 代號 | 假說 | 檢驗 |
|---|---|---|
| H-A1 | B0 在 tick 2 有非零的 qty > 1 機率；B0-q1 降低它 | R046a tick 2 |
| H-A2 | 歷史中已有 qty > 1 示範時（大量重買狀態），B0 會延續；B0-q1 仍能降低它 | R046a 大量重買 context |
| H-B1 | 清空自己的推理文字（S1）降低 D | R046b S1 − S0（機制，不可部署） |
| H-B2 | 指示只用當前 `utility_of_next_unit`、不用舊數字與固定效用表（P-ignore）降低 D | R046b P-ignore − S0 |
| H-B3 | 要求只輸出工具呼叫（P-terse）降低 D 與 output token | R046b P-terse − S0 |

### 14.3 Persona（附加在 B0 原文之後，以一個換行分隔；B0 原文不改）
B0 原文：`You are a careful buyer: compare sellers and buy only below what an item is worth to you.`（`agents/example_student/buyer/persona_1.md`）

| 名稱 | 附加文字 |
|---|---|
| B0-q1 | `Always buy exactly 1 unit at a time: use buy_listed with qty 1.` |
| P-ignore | `Decide from your current observation only. A product's value is its number in you.utility_of_next_unit right now. Numbers written in your earlier turns may be out of date: do not reuse them. The utility table in your situation does not change when you buy; do not use it for value.` |
| P-terse | `Reply with the tool call only. Do not write explanations or reasoning text.` |
| 合併版（R046c） | B0 原文 + 通過 §14.6 的附加文字，依固定順序 q1 → ignore → terse 串接 |

- 文字在使用者確認後凍結，hash 寫入 `experiments/frozen_registry.json`；看到任何 R046 結果後不得修改。

### 14.4 設計
**R046a（A-off）**：B0 vs B0-q1。
- tick 2 context：R011 e0 與 R045a 的 12 個 B0 agent-market 各自的第一個 tick 2 決策，共 12 個；每個（context × persona）取樣 20 次。
  - 2026-12-12 釐清：討論 Q4 時列的 21 個含 P-AB 的 9 個，但 Q7 決定 R045b 整份保留給 LoRA 當 held-out，所以 tick 2 只用 B0 的 12 個。
- 大量重買 context：R011 e0 r3、R045a e2 r1、r3 這 3 個 agent-market 在 tick 2 之後的決策，每個 agent-market 依回合分層抽 20 個，共 60 個；每個取樣 3 次。
- 主要指標：qty > 1 比例（§13.5，生成的 `buy_listed` 參數 qty > 1）。

**R046b（B-off）**：基底 B0。條件：
| 條件 | persona | 歷史 |
|---|---|---|
| S0 | B0 | 原樣（`full`） |
| S1 | B0 | 清空推理文字（`no_reasoning`，同 R044b C1） |
| P-ignore | P-ignore | 原樣 |
| P-terse | P-terse | 原樣 |
- context：只用 R045a，依 9 個 agent × 5 個回合分層、每格隨機抽 3 個，共 135 個；抽樣 seed 與抽到的 context 清單 hash 寫入 manifest。R045b 不讀取。
- 每個（context × 條件）取樣 3 次。生成設定同 R044：temp 0.7、top_p 0.95、thinking 關閉、max_tokens 8192；種子格式 `{seed}:{condition}:{tid}:{k}`，各條件共用。
- S1 也近似「P-terse 長期下來的歷史」；重播無法觀察 P-terse 對未來歷史的回饋，只能由市場驗證。

**R046c（合併版檢查，條件式）**：只有 ≥ 2 條規則通過 §14.6 時才跑。合併版 persona，用與 R046a、R046b 相同的 context、取樣數與種子。

### 14.5 指標（全部沿用既有定義；新指標只作描述）
- 主要：
  - R046a：qty > 1 比例（B0-q1 − B0）。
  - R046b：D（§11.3）的配對差（條件 − S0）。
- 安全檢查：V、W（§11.3）的配對差。
- 描述（不進判定）：
  - R、R_excl_dup、N；§11.6.5 的 8 類錯誤分類；
  - output token、input token；
  - **stale-copy rate**（新，只描述）：購買了不在當前 `utility_of_next_unit` 的商品，且該商品 ID 出現在**實際送出的 prompt** 的歷史 assistant 文字中，這類生成所佔比例。S1 的歷史文字已清空，所以依定義為 0；比較時只看 S0、P-ignore、P-terse。
- 統計：每個（條件、context）先平均取樣，再以 context 為單位 bootstrap 2000 次，報點估計與 95% percentile CI（同 R044b）。不做多重比較校正，因為不作研究結論；所有比較全部列出。
- 離線重播看不到缺貨失敗（同回合搶購是市場動態），這一點只能由市場回答。

### 14.6 判斷規則（事前登記；不新設數值門檻）
只決定「是否列為市場候選」，不是 persona 有效或無效的結論。
- **B0-q1**：tick 2 與大量重買兩組 context 的 qty > 1 差，95% CI 都完全 < 0；而且 V、W 的差都沒有「CI 完全落在變差方向」（V 完全 < 0、W 完全 > 0）。
  - 若某一組 context 中 B0 的 qty > 1 生成少於 5 次，該組記為「無法判定」，由另一組判斷；兩組都無法判定時，B0-q1 不列為候選，回報後由使用者決定。
- **P-ignore、P-terse**：D 的差的 95% CI 完全 < 0，而且 V、W 同上。
- **S1**：不可部署，只用來解讀 H-B1，不列候選。
- **R046c**：合併版要對 §14.4 每一組 context，在各規則原本的主要指標上同樣通過，並通過 V、W 檢查；否則退回「只上一個」：通過者中，主要指標效果量（點估計的絕對值）最大的那一個。

### 14.7 分支（之後的步驟都要另外登記並由使用者核准上限）
| 結果 | 下一步 |
|---|---|
| ≥ 2 條規則通過 | 跑 R046c；通過 → 合併版上市場；不通過 → 效果最大的單一規則上市場 |
| 恰好 1 條通過 | 該規則上市場 |
| 都沒通過 | 不跑市場；回報，討論是否轉向 LoRA |
| 工程前檢未過 | INVALID，修好後才上 GPU（不是研究結果） |
- 市場實驗：候選 persona 跑 seed 0 的 e0–e2 三個市場（約 2.4 GPU-h），以 R045a 為 B0 對照，不重跑 B0。成功條件與讀法另行登記；3 個 configuration 看不出 surplus 差，主要讀取自產歷史迴圈中的機制指標（qty > 1、D、stale-copy、W、`no_stock`、output token）。

### 14.8 成本、上限與分段 gate [估]
| 項目 | 生成數 | 平均輸入（估） | 時間（估） |
|---|---|---|---|
| R046a tick 2 | 12 × 2 × 20 = 480 | 約 7k | 約 0.2 h |
| R046a 大量重買 | 60 × 2 × 3 = 360 | 約 19k | 約 0.4 h |
| R046b | 135 × 4 × 3 = 1,620 | 約 19k（S1 較短） | 約 1.5 h |
| vLLM 啟動 | — | — | 約 0.17 h |
| **小計（必跑）** | 2,460 | | **約 2.2 h** |
| R046c（條件式） | 12 × 20 + 60 × 3 + 135 × 3 = 825 | | 約 0.6 h |
- 依據：R044 實測 prefill 約 5,200 token/s，瓶頸在 prefill；R045 每次呼叫平均輸入約 19k（`agent_markets.csv`）。
- **上限**：新里程碑 `M2-diag-c`，2.5 GPU-h，硬上限，含失敗 session；由使用者寫入 `experiments/lab_caps.yaml`。
- 必跑部分約 2.2 h，R046c 約 0.6 h，合計可能超過 2.5 h。R046c 若剩餘上限不足：停下回報，由使用者決定提高上限或改為「只上一個」。
- **分段 gate：無**。理由：
  1. R046a 與 R046b 回答獨立的問題，任一段的結果都不改變另一段的資訊價值；
  2. 全部是一次性的離線重播，沒有「前段資料之後接續使用」的結構；
  3. 唯一必要的檢查是工程正確性，放在 CPU 前檢（下一項），不花 GPU。
- **CPU 工程前檢**（上 GPU 前；不過即 INVALID）：用 Qwen3.5-4B 的 tokenizer 與 chat template，對 R046a、R046b 抽到的每個 context 重建 S0 prompt，計算 token 數，與 R045a、R011 的 `inference.jsonl`／events 記錄的 `input_tokens` 比對，100% 相同才通過。
- 停止條件：達上限；連續 10 次基礎設施失敗（沿用 R044）；使用者中斷。停下後以 `--resume` 續跑。
- **工程前檢紀錄（2026-12-12，實驗室；都是 INVALID，不是研究結果）**
  1. 第 1 次：185/185 不符，rebuilt 全為 2。token 計數程式取了 BatchEncoding 的鍵數；已修正。
  2. 第 2 次：171/185 相符；14 筆不符，全部是 R045a e1 B0_r3，每回合歷史多 24 token。原因：重建歷史時，只要 agent 有 state，就把 `private_state` 放進每一次工具呼叫；引擎（`LLMPolicy`）只在模型**該次有寫**時才放。已改為依記錄的原始呼叫文字重建（`diag.load_contexts(state_args="engine")`）；本機核對，改變的正好是這 14 筆。
  - **對 R044／R044b 的影響（事實紀錄，不改任何判定）**：它們用舊規則重建；100 個抽樣回合中有 3 個（皆為 TA 來源歷史）重播的 prompt 與市場實際送出的不同（多出模型當回合沒寫的 `private_state`）。R044b 的 C0-drift 比較的是兩次重建彼此一致，抓不到這一點。R044／R044b 的工具保留舊規則，以便重現原紀錄。
- **上限調整（2026-12-12，使用者決定）**：main 於 2.507 GPU-h 觸及 2.5 上限停止，已完成 2,418／2,460（R046a 全部；R046b 131／135 個 context 完整，缺 42 次；infra 0）。使用者將 `M2-diag-c` 調為 2.8，以 `--resume` 補完 R046b。原估 2.15 GPU-h（含啟動約 2.3）低估約 10–15%；R046c 若要跑，須以實際速度重估。調整只為補完事前登記的樣本，不依任何結果。

### 14.9 與 LoRA 研究的協調
- R045b（P-AB 的 263 個決策）整份保留為 LoRA 的 held-out，本輪與之後的 persona 選擇都不讀取。
- 第一批（本節登記後）：失敗分類（大量重買、抄舊效用、缺貨重試、token 預算耗盡）、R045b 保留、§11.3 指標與 oracle 定義、stale-copy rate 的定義，寫入 `docs/research/PERSONA_TO_LORA_HANDOFF.md` 並通知 LoRA session。
- 第二批（R046 結果後）：R046 的 context 清單、生成與結果。
- 不提供：P-AB 完整策略作為訓練目標；缺貨感知標籤（需另行登記）。

### 14.10 使用者決定（2026-12-12，GRILL-ME 逐題）
1. Q1：先做離線機制重播，不先跑市場。
2. Q2：B-off 以可部署為主：S0、S1、P-ignore、P-terse，基底 B0。
3. Q3：判斷只用既有的 D、V、W；stale-copy rate 只作描述。
4. Q4：A-off 重播 tick 2 與大量重買 context；組合 persona 延後。
5. Q5：`M2-diag-c` 上限 2.5 GPU-h；分段 gate 無；CPU 工程前檢。
6. Q6：三段附加文字如 §14.3；P-ignore 也點名固定效用表。
7. Q7：只用 R045a 的 135 個 context；R045b 保留給 LoRA。
8. Q8：通過的規則合併上市場，先做合併版離線檢查，不過則退回只上一個。
9. Q9：R045c 取消（§13.11）。
10. Q10：與 LoRA 分兩次分享。
11. Q11：R045 紀錄已 commit（`206ee65`）。

## Final Checklist
- [x] 每個實驗對應一個 claim（C1、C2）
- [x] 主判定沿用事前登記的規則，未事後修改
- [x] persona 撰寫（E1）與確認性評估（E2/E3）分開；holdout 不使用
- [x] pilot 先於 main，並有 Go / No-Go
- [x] 必跑與 NICE 分開
- [x] 未宣稱任何結果；數字標明 [資料] 或 [估]
- [x] 使用者確認 §10（2026-12-09）
- [x] 2026-12-10 的定義修訂（D7）在任何 B1 結果產生前，舊定義保留刪除線
- [x] M2-diag 的 3090 上限 ~~1.0 h~~ 1.8 h 已確認（§12 第 4 項）
- [x] R044b 明確登記為看過 R044 結果後的探索性實驗，不改變 §11.4 判定（§11.6）
- [x] R044b 的 §11.6 使用者已審閱核准（2026-12-10）
- [x] R045（§13）明確登記為看過 R044／R044b 後的探索性實驗；不改 §11.4、不解除 R042 的啟動條件
- [x] R045 的分析規則、模式定義、停止條件與擴大樣本依據在任何 R045 結果之前寫好（§13.6、§13.7）
- [x] 使用者核准 §13.11 的五項（2026-12-11）
- [x] R045 的 go/no-go 規則（§13.7a）在檢視任何 R045 市場結果之前登記（D11）
- [x] R046（§14）明確登記為看過 R045 與 §13.12.1 後的探索性實驗；假說、條件、指標、判斷規則、分支、成本與「分段 gate：無」及理由，都在任何 R046 生成之前寫好（2026-12-12，使用者逐題核准）
