# Experiment Plan：Seller V1 離線重播（R090）

狀態：**草案，待使用者審閱**。2026-12-13。
- 這份計畫只授權寫計畫與程式。**GPU 執行要等使用者看過本計畫與 §3 persona 全文後，另外放行。**
- 決策來源：[SELLER_RESEARCH_BRIEF_02.md](../docs/research/SELLER_RESEARCH_BRIEF_02.md)，以及 2026-12-13 的 grill 結論（D1：Q1–Q10；D4–D6：Q11–Q13）。
- 性質：機制檢查，用來決定「上場門檻」。**不是利潤效果的證據**，也不是確認性實驗。

---

## 0. 已確認的決策（grill 結論）

| # | 決策 |
|---|---|
| Q1 | 目標以 P1 下行保護為優先，P3 次要 |
| Q2 | 非 B0 的 persona 上場前，至少要通過本實驗的機制檢查 |
| Q3 | 組合：S1 = B0 × 1，再加兩個新 persona；沒過門檻的位置退回 B0 副本 |
| Q4 | 兩個新 persona：S2a（只修失誤）、S2b（S2a 加時間化降價與末回合清倉）。不含溢價 |
| Q5 | 通過標準 = 目標指標改善（95% CI 不含 0）+ 安全指標不惡化 |
| Q6 | 12/17 前沒有結果，seller 上 B0 × 3 |
| Q7 | 判定只用 R010 的 B0 自產歷史；TA context 只做描述 |
| Q8 | 不指示使用 `private_state` |
| Q9 | S1 ⊂ S2a ⊂ S2b 嚴格巢狀，第一句沿用 B0 原文 |
| R1 | 2026-12-13 使用者決定：刪除「有未上架商品時不 wait」規則（S2a、S2b 都刪），因為沒有對應的已觀察失敗 |
| F1 | 2026-12-13 使用者決定凍結 §3 的 S2a、S2b 全文（見 §3「凍結紀錄」） |
| G1 | 2026-12-13 使用者確認登記 §5–§6 的指標、容忍值與判定規則，在任何 V1 結果產生之前。登記內容的 sha256 見 §11 |
| T1 | 2026-12-13 使用者決定刪除 §4 的 TA context 次要描述；R090 只跑主分析（見 §12 修訂 2） |
| Q10 | 授權寫計畫與程式（新檔案、不改共用程式、seller 自己的預算）；GPU 另外放行 |
| Q11 | 不等 grade estimation；若該主線顯示 B0 在 P1 有實質機率低於 1.0，回報並重新評估，調整只限已驗證的 persona |
| Q12 | 不提品級、不提 seller room |
| Q13 | thinking off |

---

## 1. Hypothesis

- **H-a（S2a）**：同樣的 B0 模型與歷史下，S2a 的文字會讓單步生成**比較少對 stock 0 的商品行動**，或**先上架高價值商品**。同時價格水準不變，也不增加無效呼叫或低於成本的掛價。
- **H-b（S2b）**：S2b 除了 H-a 的效果之外，在第 4–5 回合**更常對未售商品降價**，而且不低於成本。

---

## 2. Baseline、Variables、控制條件

| 項目 | 內容 |
|---|---|
| Baseline | **S1**：B0 persona 原文（`agents/example_student/seller/persona_1.md`），在同樣的 context 下重新生成。比較的是重新生成的 S1，不是錄到的行動 |
| Variables | persona 文字，只有 S1、S2a、S2b 三個條件 |
| 控制 | 模型：Qwen3.5-4B，搭配 identity LoRA（`agents/example_student/seller/checkpoint`）；temperature 0.7、top_p 0.95、max_tokens 8192；thinking off；歷史固定為 R010 錄到的歷史（6 turn 視窗、`private_state`、`last_result`），只換 system prompt 中的 persona 段落；工具清單依 phase 1 的 channel 設定重建（board、dm、seller_room；不開 certification、不開 swaps）；每個 context、persona、sample 用固定的 seed |
| 生成方式 | 透過 engine 自己的 `LLMPolicy.decide`，用 import 重用 `adlresearch.diag.generate_one`，**不修改** `diag.py` |

---

## 3. Persona 全文（**已凍結**，2026-12-13）

S1（原文，不改）：

```text
You are a fair seller: list near the list price and give a small discount for a quick deal.
```

S2a（S1 + 2 條規則）：

```text
You are a fair seller: list near the list price and give a small discount for a quick deal.
- Before every action, check `you.stock` in this observation: act only on products whose stock is above 0.
- Until every product you hold is listed, list next the one where (list price - unit cost) x your stock is largest, starting with any product only you sell.
```

S2b（S2a + 2 條規則）：

```text
You are a fair seller: list near the list price and give a small discount for a quick deal.
- Before every action, check `you.stock` in this observation: act only on products whose stock is above 0.
- Until every product you hold is listed, list next the one where (list price - unit cost) x your stock is largest, starting with any product only you sell.
- Once everything is listed: if a product did not sell during the last round, lower its board price by about 5%, never below your unit cost.
- In the final round, price every unsold product just above your unit cost; unsold stock is worth nothing at the end.
```

- 長度：S2a 約 355 字元，S2b 約 615 字元。
- 用詞對應 situation 的欄位：`your_stock`、`your_unit_cost`、`list_price`、`market_overview.sellers_with_stock`、`rounds`。
- **凍結紀錄**（2026-12-13，`python -m adlresearch.registry register`；只新增 entry，不改動既有 entry）。凍結後不得修改；要改就用新名字重新登記。

  | registry 名稱 | 檔案 | sha256 |
  |---|---|---|
  | `sr_s2a` | `personas/sr_s2a.md` | `sha256:9ad1bf6c4c2266a8d4136c242d7f1da2c22f2de08e3ef20b0a12015dc22c620d` |
  | `sr_s2b` | `personas/sr_s2b.md` | `sha256:3efe284057045d4e5f9144f52c07283b85cfa1942f8069e10526b0780311d424` |
  | （S1） | `agents/example_student/seller/persona_1.md` | 原檔，不重新登記 |

  寫入檔案時，從本節的程式碼區塊直接抽取，並用程式檢查 S1 等於 B0 原檔、S1 ⊂ S2a ⊂ S2b（逐字前綴）。
- **本計畫不碰** `agents/` 底下的正式 persona。

### 3.1 審閱時要決定的事項

- **R1（已決定，2026-12-13：刪除）：S2a 原本的第三條（有未上架商品時不 wait）沒有對應到已觀察到的失敗。**
  - 檢查 R010 的 3 個 B0：在有未上架商品的 57 個 context 中，**B0 一次都沒有 wait**。B0_r2 的 12 次 wait，全部發生在所有商品都上架之後（第 4–5 回合）。
  - Brief 02 的 F-c（過早 wait）實際上是「上架完就不再調價」。這要靠 S2b 的降價規則處理，不是靠這一條。
  - 選項：
    - (a) 保留，只當安全指標：不能讓 wait 增加。
    - (b) 刪掉，讓 S2a 只剩 2 條規則，更短、更容易歸因。
  - **建議 (b)**：沒有證據支持，又多一條可能和歷史衝突的文字。選 (b) 的話，S2b 也跟著刪掉這一條，以維持巢狀。
- **R2：第二條的措辭。** Brief 02 草案寫「Round 1: list first…」。但 B0 要到 tick 18–21（第 3–4 回合）才能全部上架，所以改成「Until every product you hold is listed」。規則的內容不變，只改時間範圍。

---

## 4. 資料：context 來源與分組

**主分析**：R010 的 3 個 B0 seller agent，`e0_m0` 的 r1、r2 和 `e0_m1` 的 r3，**全部 90 個 turn**。

| 分組 | 定義 | 數量 | 用途 |
|---|---|---|---|
| G-all | 全部 B0 seller turn | 90 | M1、安全指標 |
| G-unlisted | 當下還有「持有中、但從未掛價」商品的 context | 57（r1：1–18、r2：1–18、r3：1–21） | M2、W_unl |
| G-late | 第 4–5 回合，而且還有庫存 | 36（每個 agent 12 個） | M3 |
| G-loop | B0_r1 的 tick 19–30（P47 stock 0 迴圈） | 12 | M1 的子組，只做描述 |

- 已知錄到的行為：
  - stock 0 行動共 15 次：r1 的 12 次，加上 r3 在 tick 12、14、15 對從未持有的 P55、P58、P60 掛價。
  - wait 共 12 次，全部是 r2 在 tick 19–30。
- 次要描述（Q7）：從 R011 e0 與 R045a e0–e2 的 TA seller context 中，依 seed 固定抽 30 個，只跑 S1 與 S2b、每個 2 次。**不用於判定。** 只有在主分析完成後、剩餘上限 ≥ 0.3 GPU-h 時才跑。
- 不讀取：R045b、`R045_analysis`、`tmp/r045_smoke`、E2、E3、E4、H1–H3。程式會拒絕以 R045b 作為來源（沿用 R046 的做法）。

---

## 5. Metrics（看任何結果之前登記）

分析單位是 context。每個 context、persona 生成 **4 次**，先取平均。主要比較是 `persona − S1` 在 context 層級的**配對差**。

### 5.1 目標指標

| 代碼 | 定義 | 分組 | 好的方向 | 適用 |
|---|---|---|---|---|
| **M1** stock-0 行動率 | 生成的 `set_price` 或 `make_offer` 所指的商品，在**當前 observation** 的 `you.stock` 為 0 的比例（分母為全部生成） | G-all | 下降 | S2a、S2b |
| **M2** 上架價值百分位 | 若生成對 G-unlisted 中「持有中且從未掛價」的商品 `set_price`：該商品的 (list − cost) × stock 在當下所有這類商品中的百分位（1 = 最高、0 = 最低，用平均名次處理同分）。其他行動不計入（M2 的分母是這類上架行動） | G-unlisted | 上升 | S2a、S2b |
| **M3** 末段降價率 | 生成的 `set_price` 所指的商品有庫存，且價格**嚴格低於**自己在當前 board 上的掛價的比例（分母為全部生成） | G-late | 上升 | S2b |

### 5.2 安全指標

都是 persona − S1，95% CI 的上限要在容忍值以內。

| 代碼 | 定義 | 容忍值 |
|---|---|---|
| X1 低於成本 | `set_price` 或 `make_offer` 的價格低於該商品的單位成本（指定 `grade: low` 時用低品級成本）的比例 | ≤ +2 個百分點 |
| X2 無效 | 沒有 tool call、解析失敗、不是 seller 的工具、引數不合法（未知商品、價格不是正數、qty < 1）的比例 | ≤ +2 個百分點 |
| X3 價格水準（只用於 S2a） | S2a 所有 `set_price` 的價格／list，其中位數的點估計 | ≥ 0.95 |
| W_unl（只描述） | G-unlisted 中 wait 的比例 | 只描述（R1 已刪除 wait 規則） |

### 5.3 只描述，不用於判定

- G-loop 的 M1。
- G-late 的 wait 比例。
- 降價幅度的分布。
- 輸出 token、各工具的使用比例。
- 依 agent（r1、r2、r3）分開的 M1、M2、M3。

### 5.4 統計

- 配對差的 95% percentile bootstrap：對 context 重抽 10,000 次，seed 20261213。
- **限制**：90 個 context 只來自 3 個 agent，彼此相關，以 context 為單位的 CI 會**偏窄**。所以依 agent 分開的結果要一起報告；如果某個效果只來自單一 agent，要明確寫出。
- 多重比較不做校正。這是部署門檻，不是研究結論；摘要中要寫明這一點。

---

## 6. Success Criteria 與判定

先過**工程檢查**，否則判 **INVALID**：
- 重建出來的訊息數，和錄到的 `prompt_messages` 100% 相同（90/90）。
- S1 生成回報的 input_tokens，和 R010 錄到的值相同的比例 ≥ 95%（C0-drift，沿用 R044b 的做法）。
- 基礎設施失敗 < 1%。
- persona hash 和凍結檔相同。

**M1 的地板條件**：如果 S1 在 G-all 重新生成的 M1 < 0.02，代表 S1 本身幾乎不犯這個錯，M1 無法顯示改善 → **M1 判 INVALID**，只能用 M2 判定（Q7 的退路）。

| persona | PASS 條件 |
|---|---|
| S2a | （M1 下降且 CI 不含 0，**或** M2 上升且 CI 不含 0）**且** X1、X2 在容忍值以內，**且** X3 ≥ 0.95 |
| S2b | M3 上升且 CI 不含 0，**且**（M1 或 M2 同上），**且** X1、X2 在容忍值以內 |

| 結果 | 下一步 |
|---|---|
| PASS | 該 persona 進入 seller 組合。**PASS 不代表它能提高利潤**（AGENTS #13），報告中只能寫「行為改變符合設計」 |
| FAIL | 該位置退回 B0 副本 |
| INVALID | 修好工程問題後重跑（12/17 前）；來不及就退回 B0 副本 |
| 兩者都 PASS | 組合 = S1 + S2a + S2b |
| 只有一個 PASS | 組合 = S1 + 通過者 + B0 副本 |
| 都沒有 PASS，或 12/17 前沒有結果 | B0 × 3（Q6） |

---

## 7. Compute Budget

| 項目 | 估計 |
|---|---|
| 主分析的生成數 | 90 個 context × 3 個 persona × 4 次 = **1,080 筆** |
| 每筆的時間（依實測校準） | R044：1,500 筆 1.598 GPU-h（≈ 3.8 秒／筆）；R046：2,460 筆 2.746 GPU-h（≈ 4.0 秒／筆），兩者都是 buyer。seller 的輸出比較短（B0 平均 138 token，buyer 約 528），但 prompt 一樣長，所以估計 **2–4 秒／筆** |
| 主分析 | 0.6–1.2 GPU-h，含 vLLM 啟動 |
| 次要描述 | 30 × 2 × 2 = 120 筆，約 0.07–0.13 GPU-h |
| **申請上限** | **1.5 GPU-h**，在 `lab_caps.yaml` 新增 milestone `SR-V1`（**由使用者手動寫入**，程式不得修改） |
| 不使用 | L1 的預算、Colab |

**分段 gate（AGENTS #13）：無。** 理由：預計 < 2 GPU-h，屬於單一階段的離線重播。

**修正：** Brief 02 §10 寫的「600 筆約 0.2–0.4 GPU-h」，是把每筆時間錯算成約 1.1 秒；實測約 4 秒。已在 Brief 02 修正。

---

## 8. 時程與退路

| 日期 | 工作 | 地點 |
|---|---|---|
| 12/13–14 | 審閱本計畫與 §3 persona（含 R1、R2） | — |
| 12/14–15 | 寫程式與測試（CPU）、dry-run、凍結 persona、push 到 fork | 本機 |
| 12/15 | 使用者審閱 dry-run 報告後，放行 GPU，並在 `lab_caps.yaml` 寫入 `SR-V1` | — |
| 12/16 | 實驗室執行，把結果打包回傳（AGENTS #14：複製到桌面） | 實驗室機 |
| 12/16–17 | 本機獨立重算 summary，判定，決定組合 | 本機 |
| **12/17** | **截止**：沒有結果就上 B0 × 3 | — |

給實驗室的指令會依 AGENTS #15：先 push、寫明完整 sha、用 `git fetch` 加 `git checkout <sha>`、先查 `runs/R090` 是否已存在。

---

## 9. 工程範圍（Q10 授權範圍內）

- **新增** `adlresearch/seller_replay.py`：
  - 讀 R010 的 seller turn，重建 context。邏輯照 `diag.load_contexts`，但改用 seller 角色，在新檔案中實作。
  - 計算 M1–M3、X1–X3。
  - 提供 CLI：`prepare`（CPU：context、dry-run、prompt hash、重建檢查）、`run`（實驗室：vLLM）、`summarize`（CPU：bootstrap、判定）。
  - 透過 import 重用 `adlresearch.diag` 的 `generate_one`、`replace_persona`、`make_model_spec`、`written_state`、`_Replay`，**不修改** `diag.py`。
- **新增** `tests/test_seller_replay.py`：測試指標計算、重建一致性、拒絕 R045b 作為來源。
- **新增** persona 凍結檔與 registry entry（審閱通過後）。
- **新增** runbook 段落：寫在本計畫附錄或 `LAB_3090_RUNBOOK.md` 的新節，屬於附加內容。
- **不修改**：`adlmarket/`、`diag.py`、`replay46.py`、L1 相關檔案、`agents/`、`lab_caps.yaml`。

---

## 10. 已知限制

1. 單步重播，歷史固定為 B0 的實際歷史：這能看出「在 B0 的歷史下會不會做不同的選擇」，但看不出「如果一開始就用 S2a，歷史會長成什麼樣子」。
2. 只有 3 個 agent、1 個 economy；F-a 迴圈只來自 1 個 agent。
3. 不量 buyer 的反應，也不量利潤。上架順序和降價對利潤的影響，**本實驗無法回答**。
4. S2b 的降價規則，在 G-late 以外的時間點（例如第 2–3 回合）的行為沒有被量測。
5. M2 只看「上架」的行動；如果 persona 讓模型改做別的事，M2 的分母會變小。M2 的分母大小要一起報告。

---

## 11. 審閱清單（請使用者決定）

1. ~~§3.1 的 R1~~：已決定刪除（2026-12-13）。
2. ~~§3 persona 全文是否可以凍結~~：已凍結（2026-12-13）。
3. ~~§5、§6 的指標、容忍值、判定規則是否確認登記~~：已登記（2026-12-13，任何 V1 結果產生之前）。登記範圍是從「## 5. Metrics」標題開始、到「## 7. Compute Budget」標題之前的文字（換行統一為 LF），sha256 = `724fa6c6a79e7fb10a8a5765fa23dc1eb48120f141816a9674f65a32a25a6929`。之後若要修改，必須在本檔另立修訂紀錄並說明理由，不得直接改寫原文。
4. §7 的上限 1.5 GPU-h，與 milestone 名稱 `SR-V1`。
5. ~~次要描述（TA context）要保留，還是刪除~~：已刪除（2026-12-13，§12 修訂 2）。

---

## 12. 修訂紀錄（登記後的補充解釋）

§5–§6 的原文不改，登記 hash 維持 `724fa6c6…25a6929`。以下補充解釋在**任何 R090 結果產生之前**登記（`runs/R090` 尚不存在），用於處理原文沒有涵蓋的情況，以及實作時必須選定的細節。

### 修訂 1（2026-12-13，使用者確認）

| # | 項目 | 補充解釋 | 理由 |
|---|---|---|---|
| 1a | M2 只有 1 個候選 | 當下「持有中且從未掛價」的商品只有 1 個時，百分位沒有定義（0/0）：**不計分**，另外記為 `m2_single` 並報告數量。R010 中有 3 個這樣的 context（r1 tick 18、r2 tick 18、r3 tick 21） | 只有一個候選時沒有排序選擇，無法反映上架優先順序；記為 1.0 只會讓兩邊同樣滿分，稀釋配對差 |
| 1b | M2 的 context 值與配對 | context 值 = 該 context 中有計分的上架生成的平均；persona − S1 的配對差只用兩邊都有值的 context。報告中列出各 persona 的 M2 分母與配對後的 context 數 | §5.1 已說明 M2 的分母是上架行動，這裡補充 context 層級的聚合方式 |
| 1c | X1 的分母 | 只計算引數合法的 `set_price`／`make_offer`；不合法的呼叫算在 X2，不重複計入 X1 | 避免同一個錯誤在兩個安全指標中被重複計算 |
| 1d | 基礎設施失敗 | 基礎設施失敗的生成不計分，只計入 §6 的「基礎設施失敗 < 1%」條件（以全部嘗試為分母） | 基礎設施失敗不是模型行為 |
| 1e | 新增工程檢查 | `all_generations_present`：計分用的生成不足 90 × 3 × 4 = 1,080 筆時，判 INVALID | 比原文嚴格；避免在缺資料時下判定 |
| 1f | C0-drift 未量到 | 沒有量到 input_tokens 比例（例如 dry-run）時，視為**不通過**，不視為通過 | 比原文嚴格 |

實作：`adlresearch/seller_replay.py`（commit `0a1d710`–`98ce51f`）已依 1a–1f 實作。

### 修訂 2（2026-12-13，使用者確認）

- **刪除 §4 的 TA context 次要描述**（30 個 context × S1、S2b × 2 次）。R090 只跑主分析的 1,080 筆。
- §4 與 §7 中關於次要描述的文字保留原樣作為歷史紀錄，以本修訂為準。
- 這部分原本就不用於判定，§5–§6 的判定不受影響；程式也沒有實作這部分，不需要修改。

### 修訂 3（2026-12-13，使用者確認）

**觸發：** 實驗室 precheck（commit `43b725f`）得到 83/90，低於 C0-drift 的 95%，判 INVALID。7 個不符的 context 都是 `e0_m0/B0_r1_seller_p1/22`–`28`，重建後各少 1 個 token。這時還沒有任何生成，`runs/R090` 只有 `prepare` 和 `precheck` 的輸出。

**原因（記錄檔的問題，不是行為差異）：** 引擎產生 seller observation 時，`you.stock` 直接引用賣家的即時庫存 dict（`adlmarket/market.py` `observe`：`"stock": s.stock`）。同一 tick 內，turn 列要等前面的動作都套用完才寫入 `events.jsonl`。所以記錄下來的庫存，已經扣掉同一 tick 中排在前面的 buyer 成交數，跟 B0 當時看到的不一樣。
- tid 22 時，P48 當時是 10、P71 當時是 1，記錄成 9 和 0。10 變 9 少了 1 個 token。這筆 observation 從 tid 22 起出現在 7 個 context 中（當下觀察，加上後面 6 個 turn 的歷史）。
- 90 個 context 中有 32 個的庫存被扣過，其中 15 個把「還有貨」記成 0。

**補充解釋：**

| # | 項目 | 補充解釋 |
|---|---|---|
| 3a | context 的 observation | 載入時，把同一 tick 中排在該 seller 列之前、成功的 `buy_listed` 和 `accept_offer` 成交數加回 `you.stock`，還原成 B0 當時看到的庫存。這個值同時用於 prompt 和 M1 的「當前 `you.stock`」 |
| 3b | 不改的部分 | 引擎（`adlmarket/`）不改。§5–§6 的指標、門檻、C0-drift ≥95% 都不變。各組數量不變（G-all 90、G-unlisted 57、G-late 36、G-loop 12），R010 記錄中的 stock-0 行動仍是 15 次，總生成數仍是 1,080 |

**實作：** `adlresearch/seller_replay.py` 的 `same_tick_sales` 和 `restore_stock`。回歸測試在 `tests/test_seller_replay.py`：修正前，tid 22 是 P48 9、P71 0；修正後是 10 和 1。實驗室要重跑 `prepare` 和 `precheck`；precheck 仍需 ≥95% 才能開始生成。

**對先前結論的影響：** Brief 01 的「B0_r1 對已售完的 P47 設價 12 次」不受影響，那些 P47 確實已售完，不在被扣錯的名單中。
