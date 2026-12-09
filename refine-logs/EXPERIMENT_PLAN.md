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

**狀態**：生效（2026-12-09 使用者核准 §10 全部五項）。本節取代上文 M3、M4 的原規劃；上文其餘內容保留作為 Round 1 紀錄。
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

---

## 1. 依據：B1 失敗分析摘要（R011，1 市場，B0 n=3、TA n=7）[資料]

- B0 buyer 30/30 回合全部 `buy_listed`，`private_state` 使用率 0%（TA 97–100%）。
- **H1a 機制（狀態理解）**：已無剩餘效用的商品會從 `utility_of_next_unit` 消失（不顯示 0）；B0 仍用第一回合記下的靜態效用並把賣家庫存當成自己的需求而重買（原文：「I already bought one, but there are 3 left」）。重複購買浪費：B0 平均約 $105／人，TA 約 $53。
- **H1b 機制（品項選擇）**：B0 在 10–20/29 個購買回合中，看板上有 surplus 至少高 $10 的可買品項卻沒選（TA 2–6）。B0 取得的高價值單位（效用 ≥ 37）1–5 個，TA 6–10 個。缺貨次數兩組相近。
- 粗略拆解：把重複購買浪費加回後，B0 平均約 $70，TA 約 $167 → 重複購買約佔落差 1/3，選擇效率約 2/3。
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
| B1 | identity | Strategy persona v1（buyer） | off |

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
| **M_miss** | 每 agent-market 中「錯過」回合的比例。錯過 = 回合開始的看板上，有一個有庫存且 `utility_of_next_unit` > 0 的品項，其 (下一單位效用 − 價格) 比該回合實際取得的 surplus（成功購買時為該筆的下一單位效用 − 價格，其他情況為 0）高至少 **$10** | H1b | 差 ≤ −0.15（15 個百分點）且 CI 不含 0 |
| M_negbuy | 以 (下一單位效用 − 價格) < 0 買入的單位數 | H1b 副作用檢查 | 不得上升 |
| no_call 率 | 既有 | 格式回歸檢查 | B1 ≤ 20%（gate） |

- M_miss 需要新增到 analyzer（ticket）；同一回合內被他人先買走的品項仍算可買，會略為高估，B0、B1 偏誤相同。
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
- 0 GPU：M2（persona 撰寫）、工程 ticket、分析。

---

## 6. Run Order、Gate 與解讀

| 里程碑 | Run | 內容 | 3090 時數 | Gate |
|---|---|---|---|---|
| E0 工程 | — | ticket：M_miss、機制指標成對比較、3090 帳本、R042/R043 config（見 §8） | 0 | 測試全綠；analyzer 在 R011 上重現 §1 的 M_miss（B0 10–20/29、TA 2–6） |
| **M2** | R020 | 撰寫 buyer persona v1：每條規則註明對應 H1a／H1b；≤ 8,000 字元；`check_submission` 通過；凍結並登記 hash | 0 | 使用者審閱後凍結 |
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

---

## 9. 本輪明確不做
seller persona、M3（SFT）、thinking on、persona 長度對照組、holdout 評估、persona 投資組合（3 個不同 persona）。

## 10. 使用者確認（2026-12-09，全部同意）
1. D5：AGENTS.md #12 例外延伸至 M2、M4。
2. M4 只做 buyer（§3.1）。
3. 機制指標門檻：M_dup ≤ −$20、M_miss ≤ −15 個百分點（§4.2）。
4. 3090 時數上限：pilot 2.5 h、main 16 h（§5）。
5. pilot 失敗後允許至多一次 persona 修訂（§6）。

## Final Checklist
- [x] 每個實驗對應一個 claim（C1、C2）
- [x] 主判定沿用事前登記的規則，未事後修改
- [x] persona 撰寫（E1）與確認性評估（E2/E3）分開；holdout 不使用
- [x] pilot 先於 main，並有 Go / No-Go
- [x] 必跑與 NICE 分開
- [x] 未宣稱任何結果；數字標明 [資料] 或 [估]
- [x] 使用者確認 §10（2026-12-09）
