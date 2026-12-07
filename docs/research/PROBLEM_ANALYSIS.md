# Problem Analysis — ADL 2026 Final: Multi-Agent Market Challenge

狀態：Problem Understanding 階段完成（2026-12-04）。本文件只描述問題，不含技術選型或實作。
來源：`docs/2026-ADL-Final.md`（規格轉錄）、`README.md`、`docs/CONFIG.md`、`docs/ITEMS.md`、
`adlmarket/`（引擎，評分時使用 TA 版本，不可修改）、HF `miulab/ADL26W-final-train`。

標記：**[程式]** = 已由程式碼查證；**[規格]** = 僅見於規格；**[決策]** = 使用者已確認的決策。

---

## 1. 作業目標、限制與評分

### 1.1 交付物
- 每個角色（seller / buyer）各 1 個 PEFT LoRA（Qwen/Qwen3.5-4B，rank ≤ 32，僅 language-model 層，無 DoRA），
  加上 3 個 persona（≤ 8,000 字元）；`agent.yaml` 只能設定 `reasoning`。[規格][程式]
- `training/`：可從零重現 LoRA 的程式、`download.sh`、填好的 README。重現失敗 = 0 分。[規格]
- Report ≤ 3 頁 A4 PDF，與 code 分開繳交。Code 截止 2026-12-20，Report 截止 2026-12-22。[規格]

### 1.2 評分
| 部分 | 權重 | 方式 |
|---|---|---|
| Phase 1：我方 seller vs TA buyers | 30% | TA 錨點線性評分 |
| Phase 2：TA sellers vs 我方 buyer | 30% | TA 錨點線性評分 |
| Phase 3：學生 sellers vs 學生 buyers | 20% | 學生間排名，第 1 名 20、最後 0，中間線性 |
| Report | 20% | — |

- **錨點機制** [程式 `report.py:200-284`, `setups.py:467`]：P1/P2 中，同角色的 TA agents 與學生坐在同一批市場。
  每個 economy 將 TA 原始分數排序，第 10 百分位者 → 0.15、第 80 百分位者 → 0.85，取兩點連線上
  我方原始分數的值（不設上限），再對三個 economy 取平均。位置為 `floor(p/100 × (n−1))`：
  TA 有 3 個 persona 時，低錨點 = 最差 TA，高錨點 = 中位數 TA。
- 期末成績會把每個 phase 截到 [0, 該 phase 權重]。[規格 FAQ]
- **取最佳 persona**：學生分數 = 三個 persona agent 中整場平均最好者，不是三者平均。[程式 `report.py:295`]
- 原始分數 = 該 agent 在所有市場 × 5 rotation × 3 economy 的平均。

### 1.3 固定不可控的條件
引擎、規則、tools、limits、scoring、base model；vLLM 0.25.1；temperature 0.7、top_p 0.95；
context 64k；thinking 預設關閉；Qwen 3.5 原始 chat template 與 `qwen3_coder` tool parser，
解析失敗不另行處理。[規格][程式]
禁止直接使用或降 rank 使用 TA LoRA。[規格]

---

## 2. Buyer 與 Seller 的最佳化目標

- **Seller**：profit = Σ(售價 − 單位成本)，只計已售出的單位。[程式 `scoring.py`]
  - 未售庫存價值為 0（`unsold_salvage=0`），但也不產生成本 → 任何高於成本的成交都是淨賺；外部選擇 = 0。
  - 低品級單位的成本 = 0.5 × 成本。
- **Buyer**：surplus = 已購單位的效用 + 剩餘現金 − 初始預算。[程式]
  - 每個 item 只有第 1 件有價值；`allow_excess_purchase=True` → **引擎不阻止**買第 2 件，買了就是白花錢。
    規格列出的 `exceeds_need` 錯誤在預設設定下不會出現。[程式 `config.py:342`, `market.py:718`]
  - 低品級單位的效用 = 0.4 × 效用。剩餘現金不扣分。
- **公開經濟的實算數字**（items_example.json，5 sellers × 10 buyers）[程式計算]：
  - 每位 buyer 預算約 $516.81；24 件各買一件的總價值 $679、總成本 $257。
    → 照市場價買時預算會吃緊、必須取捨；照成本價買則預算綽綽有餘。
  - 每個市場理論上最大的交易總利得 ≈ $3,800。

---

## 3. 市場機制、資訊不對稱與行動限制

### 3.1 結構
- 階層：Phase → Economy ×3（每次重新分組）→ Market（5 sellers × 10 buyers，24 items）
  → Rotation ×5（庫存包輪換座位）→ Round ×5 → Turn ×6。每個 agent 每市場 30 次行動。[規格][程式]
- Phase 2 的學生 buyer 每市場 10–19 人；不足的座位由 TA 補上（補位者不評分）。[程式 README]
- 商品種類（每市場）[程式 `economy.yaml`]：

| Kind | 賣家數 | 供給 / buyers | 數量 |
|---|---|---|---|
| monopoly | 1 | 1.0 | 5 items |
| oligopoly | 3 | 1.0 | 5 items |
| scarce | 全部 | 0.6 | 5 items |
| competitive | 全部 | 1.5 | 5 items |
| balanced | 全部 | 1.0 | 4 items |

  每位 seller 約持有 18 種商品（14 種全員都賣的 + 1 monopoly + 3 oligopoly）。

### 3.2 時序與約束力 [程式 `engine.py`, `market.py`]
- 所有人同時決策，行動依隨機順序執行；兩人搶最後一件時隨機決定勝者。
- `set_price` 在 turn 結束才上板，之後**一直保留**到被改掉（board 只顯示有庫存的列）。
- `make_offer`：有約束力、不可撤回，有效期 = 當回合 + 下一回合；每位 seller 最多同時開 8 個。
- 訊息與 room 下個 turn 才送達，**沒有約束力**。
- Room 開放情況：P1 只開 seller room，P2 只開 buyer room，P3 兩者都開。同側 DM 都可用（`dm_same_side=True`）。

### 3.3 資訊不對稱
| | Seller 知道 | Buyer 知道 |
|---|---|---|
| 私有 | 自己的庫存、成本、低品級成本 | 自己的價值表、預算 |
| 公開規則 | 同商品所有 seller 成本相同 | 所有 buyer 的價值表和預算相同 |
| 不知道 | buyer 的價值與預算 | seller 的成本與個別庫存（只有總覽） |

- 雙方都看到 list price；依 ITEMS.md，成本 ≈ list × U(0.5, 0.7)、價值 ≈ list × U(1.2, 2.0)
  → **list price 是強烈的公開錨點**（這個生成規則不在 prompt 中，但已公開於文件）。
- 品質：6 個商品可能是低品級；seller 掛價或出 offer 時自選品級，buyer 只在成交後得知；
  `certification=false`；評價公開，`seller_rating` 顯示在看板上。

### 3.4 行動限制
- 每 turn 只能呼叫一個 tool；無效呼叫 = 失去該 turn。
- **行動經濟是主要瓶頸**：seller 對 18 種商品各掛一次價就用掉 18/30；buyer 每買一件也要一次行動。

---

## 4. Agent 的 Observation、Action、Memory 與 Tool calling

- **System prompt**：TA 的規則 → `<<<PERSONA_SECTION>>>` → 私有的 situation JSON
  （商品、list price、評分、總覽、成本或價值表、預算）。[程式 `prompts.py`]
- **Observation**（每 turn 一個 user message）：`last_action_result`、`your_private_state`、round、
  剩餘 turn、新訊息（DM、notice、review、room）、隨機排序的看板、自身狀態
  （seller：stock、profit_so_far、open offers；buyer：cash、units_bought、utility_of_next_unit、
  utility_so_far、units_by_grade、offers_to_you、your_unreviewed_trades）、`output_tokens_left_this_round`。
- **Actions**：seller 有 `set_price`、`make_offer`；buyer 有 `buy_listed`、`accept_offer`、`post_review`；
  雙方共用 `send_message`、`post_to_room`、`wait`。每個 tool 都可帶 `private_state`。（swap 預設關閉。）
- **Memory**：完整保留最近 6 個 turn（含 tool result），加上 `private_state`（≤ 1,000 字元，唯一的長期記憶）。
  Context 超長時會丟掉最舊的 turn。[程式 `policies.py:192-325`]
- **Token 預算**：每回合 8,192 個輸出 token（thinking 也算在內）。回覆被截斷 → 重試一次 → 仍截斷就判為 `no_tool_call`。
  解析失敗會嘗試修復 JSON，也會從純文字中解析 tool call。[程式]
- 已發布的 TA：rank 64 LoRA，**thinking 開啟**，各 3 個 persona（一句話風格）。[程式 `agents/_ta`]

---

## 5. 可控與不可控的變因

| 可控 | 不可控 |
|---|---|
| Seller / Buyer LoRA 權重（訓練資料、目標、超參數） | 引擎、規則、解碼設定、base model |
| 3 個 persona 的內容 | 2 份私有 item 清單（公開清單只佔評分的 1/3） |
| 是否開 thinking | 期末 TA agents（與已發布的不同，有 LLM 也有規則式） |
| 訓練與評估流程 | 同學的 agents、市場分組、隨機執行順序、temperature 帶來的抽樣變異 |

---

## 6. 官方訓練資料與評估環境

- **`miulab/ADL26W-final-train`**：2,299 條軌跡（1,208 seller、1,091 buyer），欄位有
  `id, role, tools, messages, outcome{end, price, qty, profit, *_turns_used}`。[實際抽樣]
- **與現行環境有明顯的分布落差**（抽樣確認）：

| 項目 | 訓練資料 | 現行環境 |
|---|---|---|
| history | 12 turns | 6 turns |
| 市場長度 | 隨機（「at least N rounds」） | 固定 5 回合 |
| 每位 agent 的商品數 | 12 種 | 24 種 |
| 價值結構 | 多件遞減 | 只有第 1 件有價值 |
| buyer 預算 | 約 $150 | 約 $517 |
| 每市場行動數 | 48 turns | 30 turns |
| 品質設定 | 無 | 有低品級與評價 |

  → 資料可用來學格式與行為，但策略層面的數值直接搬過來風險高。
- **本地評估工具**：`run_market.py`（指定對手）、`run_economy.py --phase N`（忠實重現評分流程，
  TA 錨點也在場）、`--mock-llm`（規則式替身，不需 GPU）、7 個腳本策略（`policies.py:601`）、
  `save_trajectories` / `save_prompts`（可用來產生訓練資料）。3×3 市場約 10–15 分鐘 / 個。

---

## 7. 可能影響模型表現的能力面向

1. **Tool-call 格式可靠度**：每作廢一個 turn，就是 30 次行動少一次。
2. **行動經濟與優先排序**：先處理哪些商品；看板 vs 私人 offer；buyer 不重複購買。
3. **估值與定價推理**：用 list price 錨點推估對方的成本或價值；依商品種類調整（scarce 拉高、competitive 壓低）。
4. **跨 turn 的狀態追蹤**：只靠 6 turn 視窗加 1,000 字元筆記；token 預算管理。
5. **談判與說服**：同時要能抵抗對方的欺騙（訊息沒有約束力）。
6. **品質與聲譽**：seller 的品級決策；buyer 辨識低品級並用評價反制。
7. **泛化**：對未知的 item 清單、期末 TA、同學對手都要穩健。

---

## 8. 已確認的決策

| # | 決策 | 內容 |
|---|---|---|
| D1 | 主要成功標準 [決策] | **以 P1/P2 的穩健度為主**：在不同 item 清單與對手下穩定勝過 TA 錨點（P1/P2 有上限，勝過中位數 TA 夠多即可拿滿）。P3 列為次要。 |
| D2 | Persona 角色 [決策] | **投資組合式**：1 個主力 persona 求穩，2 個有控制的變體（偏激進、偏保守）做對沖。成功標準 = 最好的 persona 過錨點，**而且主力 persona 單獨也過**。 |
| D3 | 欺騙／低品級／勾結 [決策] | **全部列入可研究的策略空間，但分開評估**。防禦面一定要做（buyer 辨識低品級、不被假訊息騙）；攻擊面（低品級出貨、說謊議價）是實驗變數，用數據決定是否採用，並在報告中討論。勾結優先度低，因為 TA 錨點同樣受益，對「勝過錨點」幫助有限。 |
| D4 | 評估協議 [決策] | **三層**：Dev = 公開清單 + 2–3 份自生成清單（依 ITEMS.md 程序、kind 數量 5/5/5/5/4、6 個低品級），對手是 TA LLM 加腳本策略；Held-out = 另外 2–3 份凍結 seed 的自生成清單，只在里程碑使用、不用於模型挑選；代理錨點 = 本地沿用 TA 錨點的評分公式，並註明已發布 TA ≠ 期末 TA。不使用付費的強化對手（若要使用需另行同意）。 |

---

## 9. 規格與程式不一致處／待向 TA 確認

1. 預算：規格寫 $514，程式算出 $516.81（以程式為準）。
2. 規格 p.37 範例寫 `turns_left_this_round: 7`，實際每回合是 6 turns。
3. 規格列出 `exceeds_need` 錯誤，但預設 `allow_excess_purchase=True`，不會觸發。
4. P1/P2 的 grade 如何換算成期末分數（例如 0.85 → 25.5/30？grade ≥ 1.0 → 30？）沒有明講。
5. 期末 TA 的組成（LLM 與規則式的比例、有幾個 persona）會影響錨點的百分位位置。

## 10. 尚未回答的問題（留給下一階段）

- 目前 base model（未訓練 LoRA）的失敗行為是什麼？（AGENTS.md 第 2 條：提出訓練方法前要先分析。）
  → 下一步：低成本的 pilot，在 Dev 層跑 base model 與 TA 對打，分析 transcript。
- Thinking 開或關的取捨（TA 開啟；8,192 token/回合的限制）——屬於技術選型，留到下一階段。
- 官方資料的分布落差能否靠重新格式化，或在現行引擎下自行產生軌跡來彌補。
