# Multi-Agent Research Brief 01：Buyer 之間的競爭與 Policy Diversity

日期：2026-12-16。研究 Session（Task B）。只做 CPU 分析與文獻調查，沒有用 GPU、沒有生成、沒有開新市場、沒有修改 persona／LoRA／共用程式／預算。
分析腳本與輸出：`.scratch/multi-agent-research/`（README 說明每個檔案）。

標記：**[程式]** 由引擎程式碼查證；**[規格]** 官方規範 `docs/2026-ADL-Final.md`；**[資料]** 本 repo 既有市場紀錄重算；**[模型]** 依明列假設的粗估；**[文獻]**；**[假說]** 待驗證。
依 AGENTS.md 第 7 條，每節結論分成 FACT（已驗證）、HYPOTHESIS（可能解釋）、OPEN（尚未回答）。

資料使用聲明：
- 只讀 R085a、R085b（E4）、R011、R045a e0–e2（E1）、R010 e0_m0／e0_m1（E1，TA-only buyer）、R084 generations。腳本拒絕任何含 `R045b` 或 `R045_analysis` 的路徑。
- E4／R085 只做描述性診斷，沒有用來選擇 checkpoint、persona 或任何設定。
- 閱讀背景時讀到了 `research-wiki/experiments/r045.md`，該頁的摘要數字混有 R045b 的彙總值；本報告**沒有使用**那些數字。

---

## 1. Executive Summary

**一句話：在正式比賽中，我們的三個 buyer 永遠不會在同一個市場，所以「三個 L1 互相搶貨」在正式計分下不存在；R085 看到的內部競爭是測試配置造成的。值得處理的是外部的擁擠（所有 buyer 共用同一張效用表、看同一個 board，因此一起湧向同一個最佳 listing），但目前估得到的改善很小，且無法在 2 GPU-h 內用市場驗證。建議保留三個相同的 L1 buyer，不為 policy diversity 投入 GPU。**

1. **[程式] 正式配置下內部競爭為零。** `adlmarket/casting.py:_split` 把同一學生的 persona 複本（`variant_of` 相同）分到不同市場，只要該 economy 的市場數 ≥ 3。用未修改的引擎配位程式模擬（50 個種子 × 3 個 economy），班級 ≥ 9 人時，Phase 2 與 Phase 3 共 0 次同市場（§2.1）。
2. **[規格] 成績取三個 persona 的最大值，不是加總。** 「team total」不是正式目標；三個 persona 是三個獨立的抽樣。
3. **[資料] R085 的內部競爭確實存在，但它是配置的產物。** R085 把 3 個 L1（同 LoRA、同 persona）放在同一市場。L1 的 76 次 no_stock 中，有 33 次（43%）如果沒有其他 L1 同 tick 先買就不會發生，這是可避免比例的上界；正式比賽中這個比例是 0。
4. **[資料] 擁擠是整個市場的現象，不是 L1 特有。** E4 中 L1 每次購買，平均有約 4.1 個其他 buyer 在同一 tick 搶同一個 listing。TA 是 3.8 個，B0 是 2.3 個。L1 與 L1 選同一 listing 的比例（0.67）**低於**兩者 oracle 最佳 listing 相同的比例（0.73）。也就是說，L1 的趨同來自「效用表與 board 都相同」這個市場結構，L1 並沒有比理性的趨同更同質。
5. **[資料] L1 的 no_stock 主要輸給外部。** 單一來源中，TA 先買走佔 43%（33/76），其他 L1 先買走只佔 16%（12/76）。TA 在 75 次搶輸的事件中有 56 次是關鍵（pivotal，見 §5.1）。
6. **[資料] 只改 persona 改變不了 L1。** R084 中，L1 換 persona（P-AB↔P-AB′）的動作一致率是 0.925，和同一 persona 換種子的 0.875–0.925 一樣。L1 的訓練標籤本來就與 persona 無關（`l1data.assign_personas` 輪替 persona、target 相同）。
7. **[模型] 單方面的庫存感知改排序**，在 E4 對 L1 約多 $0.28／決策（約 $8／市場）。相比 B0 複本 SD 約 $114，這小到無法用 2 GPU-h 的市場實驗偵測。

---

## 2. Market and Scoring Mechanism

### 2.1 正式比賽的配位（Phase 2：TA seller × 學生 buyer）

| 問題 | 答案 | 依據 |
|---|---|---|
| 三個 buyer 怎麼產生 | 一個 buyer LoRA ＋ persona_1..3 → 三個 agent `<id>_p1..p3`，`variant_of=<id>` | [規格 p.20、p.49]；[程式 `config.py` expand_agents] |
| 會不會在同一市場 | **不會**（市場數 ≥ 3 時）。`_split`：「Persona copies of one agent file go to different markets whenever there are at least as many markets as copies」 | [程式 `casting.py:_split`] |
| 市場數 | Phase 2：floor((3N＋TA 錨點) / 10)；Phase 3：seller 端 exact，ceil(3N/5) | [程式 `markets_per_repeat`] |
| 每個市場的對手 | Phase 2：約 9 個**其他學生**的 buyer（TA 錨點的 3 個 persona 也分散到不同市場，最多 1 個）；Phase 3：約 5 個學生 buyer，其餘由 TA buyer 補滿 10 個 | [程式 `setups.economy_run`、`_pad`]；模擬 |
| 每個 economy 重新分配 | 是，3 個 economy 各分配一次 | [程式 `plan_markets`] |

配位模擬（`casting_sim.py`，未修改的 `plan_markets`，50 個種子 × 3 個 economy）：

| 學生數 | Phase | 每個 economy 的市場數 | 同一學生 ≥ 2 個複本同市場的次數 |
|---|---|---|---|
| 5 | 2 | 1 | 750/750（全部同市場） |
| 8 | 2 | 2 | 1200/2400 |
| 9 | 2 | 3 | **0**/4050 |
| 10–150 | 2 | 3–45 | **0** |
| 5–150 | 3 | 3–90 | **0** |

→ 只有班級少於 9 人時，三個 buyer 才可能同場。ADL 正式班級遠多於 9 人。

### 2.2 效用、資訊與執行順序

- **效用相同**：預設 `buyer_values: shared`，同一市場所有 buyer 的效用表與預算相同 [程式 `config.py:376`；規格 p.28 "Every buyer has the same utility table and the same budget"]。
- **同時決策、隨機順序執行**：每個 tick 所有 agent 先 `observe`，再以隨機順序 `apply`，順序也就是 `events.jsonl` 的紀錄順序 [程式 `engine._sub_step`；規格 p.35 "Two buyers racing for the last unit: a random winner"]。`free_messages` 預設 0，每個 tick 一個動作。
- **缺貨**：執行當下 `stock < qty` → `no_stock`，並浪費這一回合。board 隱藏庫存為 0 的列，但 listing 仍存在，所以買已售完的商品會得到 `no_stock`，不是 `not_listed` [程式 `market._trade`、`board`]。庫存不預留；offer 不鎖貨。
- **供給**：scarce 商品每 10 個 buyer 只有 6 件 [規格 p.25]。即使所有人策略完美，每個 scarce 商品也有 ≥ 4 個 buyer 買不到。這是零和的。
- **計分**：buyer 分數是 surplus，對 markets × 5 rotations × 3 economies 取平均；成績是 TA 錨點直線上的位置，不設上限；**學生取三個 persona 中最好的一個**。phase 分數在期末換算時會截在該 phase 的配分範圍 [規格 p.2、p.53–54；程式 `GradingSpec`]。
- **規則限制**：一個 buyer LoRA（rank ≤ 32）＋最多 3 個 persona。不同 persona 可以有不同策略文字，但共用同一個 LoRA [規格 p.20、p.48–50]。協調、共謀、欺騙都允許；訊息不具約束力；Phase 2 開放 buyer room [規格 p.61、p.64、p.32]。所以不存在「禁止的協調」，但每次發言都要用掉一個 tick。

### 2.3 判讀

- FACT：正式計分下，三個 buyer 之間沒有互動。最大化單一 buyer 的決策品質，就等於最大化每個 persona 的分數，因此也最大化 max。
- FACT：每個 buyer 面對的是外部擁擠：最多 9 個效用相同、看同一 board 的對手。
- OPEN：其他學生 buyer 的策略分布未知。public TA 不是正式評分 TA [規格 p.2]。

**依任務要求，正式市場不支持「內部競爭」這個研究假設，所以本題的研究優先度應降低。** 下面的實證分析仍然完成，用來回答兩件事：R085 的 no_stock 從哪裡來；外部擁擠是否值得處理。

---

## 3. Competition Metrics（定義）

全部由 `collisions.py` 計算。執行順序用 events 的行順序（重播與引擎一致：2254/2254 次購買嘗試的結果與重建的庫存相符）。

| 指標 | 定義 |
|---|---|
| Same-tick action overlap | 兩個 buyer 同一 tick 的 (tool, 正規化參數) 完全相同的比例 |
| Same-item selection rate | 兩者同 tick 都嘗試購買時，選中同一 product 的比例 |
| Same-listing selection rate | 同上，但要求同一 (seller, product)，也就是同一批庫存 |
| Inventory-adjusted collision | 同一 listing，且兩者合計 qty > tick 開始時的庫存 S0（真正互相擠掉） |
| Oracle-implied overlap | 兩者各自依當下 observation 的 label oracle（`l1audit.label_oracle`）最佳 listing 相同的比例，代表「理性趨同」基準 |
| Pairwise policy similarity | 整場的 product 嘗試次數向量 cosine；最終買到的商品集合 Jaccard |
| Per-capita competitor rate | 某群 buyer 每次購買時，同 tick 同 listing 的其他嘗試者人數，除以該群其他成員數 |
| Demand–stock gap | 每個 (tick, listing)：嘗試件數 − S0 的正數部分 |

---

## 4. Empirical Collision Analysis

### 4.1 成對指標（同一 economy 內合併；每對、每 tick）

| econ | 配對 | 對數 | 同動作 | 同 listing／都買 | 庫存調整碰撞／都買 | oracle 同 listing | cosine | Jaccard |
|---|---|---|---|---|---|---|---|---|
| E4 | **L1–L1** | 6 | 0.683 | **0.672** | **0.195** | **0.733** | 0.872 | 0.626 |
| E4 | L1–TA | 24 | 0.499 | 0.512 | 0.164 | 0.634 | 0.794 | 0.495 |
| E4 | TA–TA | 12 | 0.469 | 0.515 | 0.166 | 0.601 | 0.787 | 0.547 |
| E4 | L1–B0 | 18 | 0.244 | 0.269 | 0.148 | 0.488 | 0.716 | 0.511 |
| E4 | B0–B0 | 6 | 0.200 | 0.220 | 0.119 | 0.718 | 0.683 | 0.546 |
| E4 | B0–TA | 24 | 0.233 | 0.264 | 0.137 | 0.503 | 0.621 | 0.344 |
| E1 | B0–B0 | 12 | 0.206 | 0.313 | 0.239 | 0.824 | 0.617 | 0.397 |
| E1 | TA–TA | 84 | 0.385 | 0.433 | 0.169 | 0.529 | 0.823 | 0.592 |
| E1 | B0–TA | 84 | 0.202 | 0.261 | 0.138 | 0.523 | 0.534 | 0.337 |
| E1 TA-only | TA–TA | 90 | 0.361 | 0.401 | 0.165 | 0.643 | 0.816 | 0.536 |

逐 run（E4）：L1–L1 同 listing 0.609／0.736，對應 oracle 0.632／0.835；碰撞 0.195／0.195。

不同 economy 不合併；E1 與 E4 的商品、價格、對手組成都不同。L1 只出現在 E4（R085）。

### 4.2 誰和誰搶（每次購買的同 tick 同 listing 共同嘗試者，人均）

| econ | 焦點 | 購買次數 | L1／人 | B0／人 | TA／人 | 期望共同嘗試者總數 |
|---|---|---|---|---|---|---|
| E4 | L1 | 174 | 0.672 | 0.264 | 0.494 | 0.672×2 + 0.264×3 + 0.494×4 ≈ **4.1** |
| E4 | TA | 224 | 0.512 | 0.260 | 0.500 | ≈ 3.8 |
| E4 | B0 | 172 | 0.267 | 0.215 | 0.254 | ≈ 2.3 |
| E1 | TA | 769 | — | 0.259 | 0.412 | — |
| E1 | B0 | 352 | — | 0.310 | 0.242 | — |

### 4.3 需求與庫存

E4：235 個 (tick, listing) 中有 90 個需求 > 庫存，超出 255 件。超出最多的是 scarce（110）、balanced（58）、oligopoly（57）。E1 的結構相同（scarce 佔超出量最多）。

### 4.4 判讀

- FACT：L1 兩兩之間的重疊在所有配對中最高（同 listing 0.67、碰撞 0.195）。但 L1 選同一 listing 的比例低於它們 oracle 最佳 listing 相同的比例（0.672 vs 0.733）。
- FACT：TA–TA 與 L1–TA 的重疊（0.51）接近 L1–L1。B0 偏低（0.22–0.27），因為 B0 常偏離 oracle（B0–B0 的 oracle 同 listing 0.72，實際只有 0.22）。
- HYPOTHESIS：碰撞主要來自市場結構：效用相同、board 相同、scarce 供給 0.6。任何接近貪婪最佳的策略都會一起湧向同一個 listing；L1 只是比 B0 更接近貪婪最佳。「相同 LoRA 造成額外的同質性」沒有證據支持。
- OPEN：只有 2 個 E4 市場；成對資料在同一 tick 內彼此相關，所以不做 CI。

---

## 5. Stockout Attribution（逐筆）

### 5.1 方法

對每一次 `no_stock`：
- 從 market_start 快照重建庫存，依 trade 順序逐筆扣減。
- 取得 tick 開始時的庫存 S0、執行當下的庫存，以及同 tick 內比它早執行、買走同一 listing 的人。
- 分類：
  1. 自己群（同 LoRA）先買
  2. TA 先買
  3. B0／其他先買
  4. 多群共同
  5. 其他機制：tick 開始時庫存已 < qty，也就是目標已售完或 qty 大於庫存
  6. 無法判定
- 再做 **pivotal 分析**：如果拿掉某一群在同 tick 先買的件數，這次購買是否會成功。這個分析處理多方共同耗盡庫存的情況。

### 5.2 結果

| econ | 群 | no_stock | 1 自己群 | 2 TA | 3 B0/其他 | 4 多群 | 5 其他機制 | 6 無法判定 |
|---|---|---|---|---|---|---|---|---|
| E4 | **L1** | 76 | 12 (16%) | **33 (43%)** | 5 (7%) | 25 (33%) | 1 (1%) | 0 |
| E4 | B0 | 63 | 7 (11%) | 19 (30%) | 8 (13%) | 17 (27%) | 12 (19%) | 0 |
| E4 | TA | 97 | 33 (34%) | — | 29 (30%) | 28 (29%) | 7 (7%) | 0 |
| E1 | B0 | 127 | 38 (30%) | 64 (50%) | — | 13 (10%) | 12 (9%) | 0 |
| E1 | TA | 324 | 195 (60%) | — | 56 (17%) | 24 (7%) | 49 (15%) | 0 |
| E1 TA-only | TA | 263 | 211 (80%) | — | — | — | 52 (20%) | 0 |

Pivotal（E4 L1，75 次搶輸）：其他 L1 是關鍵 33 次（44%），TA 56 次（75%），B0 15 次（20%）。三者可以重疊。

細節（E4 L1）：
- 依商品種類：scarce 42、oligopoly 16、balanced 12、competitive 6。
- 依 S0：1 件 36 次、2 件 19 次、3–4 件 20 次、0 件 1 次。
- 76 次全部是 `buy_listed`；其中 50 次的目標是它自己的 label-oracle 最佳。
- 類別 5 幾乎只出現在 B0 與 TA（買已經不在 board 上的商品，也就是追逐舊資訊）；L1 只有 1 次。

### 5.3 判讀

- FACT：在 R085 的配置下，L1 有 16% 的 no_stock 只輸給其他 L1。如果完全消除其他 L1 同 tick 的購買，最多可避免 43%（33/76），這是上界。正式配置下這兩個數字都是 0（§2.1）。
- FACT：最大的單一來源是 TA（43%）。多群共同的事件中，TA 也大多是關鍵。
- FACT：B0 有 19% 的 no_stock 是追逐舊資訊（類別 5），L1 只有 1%。L1 的 no_stock 幾乎全是**同時搶最後幾件**（S0 ≤ 2 佔 72%）。
- HYPOTHESIS：L1 的 no_stock 率略高於 B0（0.40／0.47 vs 0.38／0.35），因為 L1 更常選 oracle 最佳 listing，而這正是所有人都搶的 listing：E4 中 oracle 最佳且 S0 = 1 的購買成功率只有 0.23（L1 是 0.13，n=30），其他 listing 是 0.42（§6.3）。這不是 L1 的「錯誤」，是貪婪最佳在擁擠市場的代價。

---

## 6. Economic Impact

### 6.1 一次 no_stock 值多少

- **回合是有限的，預算不是。** E4 每個 buyer 約 29 次購買嘗試，約一半失敗。市場結束時，L1 的 oracle 最佳淨值仍是 $0–$2.60（平均 $1.42），而現金還剩 $105–$229 [資料 `end_state`]。也就是說，邊際的限制是回合數，不是錢。
- **每次失敗的機會成本**：
  - 下界 ≈ 市場結束時邊際品項的淨值，約 $1.4：失敗只是把所有購買往後推一格，最後掉的是最不值錢的那件。
  - 上界 ≈ 當下仍有庫存的最佳替代品淨值。L1 的 no_stock 事件中平均是 $5.71（目標本身平均 $12.97）[資料]。
- L1 搶輸後，有 24/76 次之後仍買到同一 product（平均淨值 $8.82）。從未買到的 product，合計目標淨值 $399（2 個 run × 3 個 L1；同一 agent 同一 product 只算一次）。scarce 的零和性質下，這些淨值大多會轉給別的 buyer，換手法無法讓所有人都拿到。

### 6.2 內部競爭的團隊損失（只在 R085 這種配置下有意義）

- **L1 輸給 L1 時，商品仍留在團隊內。** 團隊損失只有一個回合，不是商品的 surplus。
- 下界：12 次只輸給 L1 × $1.42 ≈ $17／2 個 run，約 $3／L1 agent-market。
- 上界：33 次 L1 為關鍵 × $6.19（這些事件的平均替代品淨值）≈ $204，約 $34／L1 agent-market。上界把每次都當成替代品完全損失。
- 對照：L1 平均 surplus $131.1（SD $30.3，6 個 agent-market）。
- **正式比賽：0**（§2.1）。

### 6.3 分散策略可能的收益與代價

成功率（E4，所有 buyer）：

| 目標 | S0=1 | S0=2 | S0=3–4 | S0≥5 |
|---|---|---|---|---|
| 自己的 oracle 最佳 | 0.23 | 0.38 | 0.63 | 0.97 |
| 其他 listing | 0.42 | 0.73 | 0.83 | 0.90 |

（E1 方向相同：0.28／0.52／0.68／0.95 vs 0.39／0.66／0.78／0.95）

**分散的代價**是放棄最佳 listing，改買次佳的另一個 listing [資料 `congestion.md` §2]：

| econ | 群 | 平均最佳淨值 | 平均次佳（不同 listing） | 平均差 | 差 ≤ $1 | 次佳是同 product、另一個 seller |
|---|---|---|---|---|---|---|
| E4 | L1 | $11.65 | $5.49 | $6.16 | 40% | 14% |
| E4 | TA | $11.77 | $5.66 | $6.11 | 43% | 16% |
| E1 | TA | $16.53 | $9.41 | $7.12 | 27% | 22% |

「最佳 listing 很搶（S0 ≤ 2），而且有一個差距 ≤ $1、庫存 ≥ 3 的替代品」這種幾乎免費的分散機會很少：E1 各市場 1/287、15/281、22/290、19/285，約 5%。

**單方面的庫存感知改排序 [模型]**：
- 評分方式：EV = p̂(是否 oracle 最佳, S0) × 淨值。p̂ 用另一個 economy 估計，避免同一份資料又估又評。
- E4 L1：改變 27% 的選擇，每個決策 +$0.28，乘 29 回合約 **+$8／市場**。TA +$12，B0 +$13。
- E1 TA／B0：+$45／+$67，因為 E1 商品價值較高。
- 假設：
  1. 其他人行為不變，只對 10 人中的 1 人單方面偏離成立；
  2. 失敗 = 該回合價值 0；
  3. p̂ 是觀察性比率，有選擇偏誤（誰去搶什麼不是隨機的）；
  4. 忽略之後重試的可能。
- 這是篩選用數字，不是效果估計。

### 6.4 多樣性對個體表現的代價（best-of-3）

正式成績取 E[max(S₁,S₂,S₃)]，三個 persona 在不同市場，彼此獨立。

[模型] 假設每個 persona 的平均分數 SD ≈ $17：L1 6 個 agent-market 的 SD $30 除以 √3 個獨立市場；這低估了正式 TA 與其他學生帶來的變異。在此假設下：

| 組合 | E[max] 相對單一 persona 平均 |
|---|---|
| 三個相同 | +$14（SD $30 時 +$25） |
| SD $30 時，一個 persona 平均 −$10、變異相同 | +$22.6（比三個相同少約 $3） |
| SD $30 時，一個 persona 平均 −$10、SD ×1.5 | +$26.7（多約 $1） |

- 三個相同的 L1 已經自動拿到「抽三次取最大」的好處。
- 多樣性只有在新 persona 的平均更高，或變異明顯更大時才有價值。
- 但 L1 對 persona 不敏感（§8.2），所以兩者都很難靠 persona 達成。

---

## 7. Literature Review

| 主題 | 文獻 | 對本題的意義 |
|---|---|---|
| Congestion games | Rosenthal 1973, *A class of games possessing pure-strategy Nash equilibria*, IJGT [doi:10.1007/BF01737559](https://doi.org/10.1007/BF01737559) | 每個 tick 搶 listing 是擁擠賽局：收益隨同選人數下降，存在純策略均衡 |
| 自私行為的效率損失 | Roughgarden & Tardos 2002, *How bad is selfish routing?*, JACM [doi:10.1145/506147.506153](https://doi.org/10.1145/506147.506153) | 全員貪婪的 price of anarchy 有上界；我們只控制 1/10 的 buyer，只能做單方面最佳回應 |
| 反協調／少數者賽局 | Arthur 1994, *Inductive reasoning and bounded rationality*（El Farol），AER 84(2)；Challet & Zhang 1997, Minority Game, [arXiv:adap-org/9708006](https://arxiv.org/abs/adap-org/9708006) | 「大家都去就沒位子」：同質預測會自我挫敗，異質策略在群體層級較有效率 |
| 去中心化反協調 | Cigler & Faltings 2013, *Decentralized anti-coordination through multi-agent learning*, JAIR 47 [jair.org/10824](https://jair.org/index.php/jair/article/view/10824)，[arXiv:1402.0583](https://arxiv.org/abs/1402.0583) | 用隨機整數訊號＋學習達成不碰撞的分配。需要重複互動與學習期，30 個 tick、每場換對手的設定不適用 |
| 多玩家 bandit 碰撞 | Liu & Zhao 2010, IEEE TSP，[arXiv:0910.2065](https://arxiv.org/abs/0910.2065)；Rosenski, Shamir & Szlak 2016, *Musical Chairs*, ICML [PMLR v48](https://proceedings.mlr.press/v48/rosenski16.html) | 碰撞 = 雙方都拿不到獎勵，與 no_stock 同構。不靠通訊的解法要靠隨機化或輪流，前提都是**同一團隊的多個玩家**；正式比賽中我們每場只有 1 個 |
| Dec-POMDP | Bernstein et al. 2002, *The complexity of decentralized control of MDPs*, Math. of OR [doi:10.1287/moor.27.4.819.297](https://doi.org/10.1287/moor.27.4.819.297) | 去中心化協調的一般框架；最佳解計算上不可行（NEXP-complete） |
| MARL 綜述 | Zhang, Yang & Başar 2021, *Multi-Agent RL: A Selective Overview*, [arXiv:1911.10635](https://arxiv.org/abs/1911.10635)；Lowe et al. 2017, MADDPG, [arXiv:1706.02275](https://arxiv.org/abs/1706.02275) | 混合合作／競爭的設定；正式比賽中我們的三個 agent 之間是「不互動」，連混合都不是 |
| 共享參數與同質化 | Christianos et al. 2021, *Selective Parameter Sharing*, ICML [arXiv:2102.07475](https://arxiv.org/abs/2102.07475)；Li et al. 2021, *Celebrating Diversity in Shared MARL*（CDS），NeurIPS [arXiv:2106.02195](https://arxiv.org/abs/2106.02195) | 共享參數會讓 agent 行為趨同，限制**同一團隊在同一環境中**的協作。本題的前提（同場協作）在正式比賽中不成立 |
| Policy diversity | Parker-Holder et al. 2020, DvD, NeurIPS [arXiv:2002.00632](https://arxiv.org/abs/2002.00632)；Lupu et al. 2021, TrajeDi, ICML [PMLR v139](https://proceedings.mlr.press/v139/lupu21a.html) | 多樣性主要用於探索與對未知夥伴的穩健性，訓練時需要 population／RL 迴圈 |
| 演算法單一化 | Kleinberg & Raghavan 2021, *Algorithmic monoculture and social welfare*, PNAS 118(22) [arXiv:2101.05853](https://arxiv.org/abs/2101.05853)；Bommasani et al. 2022, *Picking on the same person*, NeurIPS [arXiv:2211.13972](https://arxiv.org/abs/2211.13972) | 所有人用同一個「較準」的演算法，可能讓**群體**變差；這是對市場福利的論點。我們的目標是個體分數，所以只在「其他學生也都貪婪」時，反向利用擁擠才有好處 |
| 羊群行為 | Banerjee 1992, *A simple model of herd behavior*, QJE [doi:10.2307/2118364](https://doi.org/10.2307/2118364) | 同資訊 → 同選擇 |
| 多樣性 vs 個體能力 | Hong & Page 2004, PNAS 101(46) [doi:10.1073/pnas.0403723101](https://doi.org/10.1073/pnas.0403723101) | 團隊多樣性可能勝過高能力個體。前提是團隊分數取決於整體；我們的成績取最大值，且三者不同場 |
| Persona 效果 | Zheng, Pei & Jurgens 2024, *Personas in system prompts do not improve performances of LLMs*, Findings EMNLP [arXiv:2311.10054](https://arxiv.org/abs/2311.10054) | system prompt persona 對表現的影響小且難預測，與本專案 R044 一致 |
| 微調壓縮輸出多樣性 | Kirk et al. 2024, *Effects of RLHF on LLM generalisation and diversity*, ICLR [arXiv:2310.06452](https://arxiv.org/abs/2310.06452) | 微調（尤其 RLHF）會降低輸出多樣性；L1 的確定性 SFT target 也是同一方向的壓縮 |
| LLM 代理市場 | Bansal et al. 2025, *Magentic Marketplace*, [arXiv:2510.25779](https://arxiv.org/abs/2510.25779) | LLM 代理在市場中有系統性偏誤（first-proposal bias），規模大時福利下降 |

文獻小結：
- 多樣性與去中心化反協調的收益，都建立在「多個受控 agent 在**同一個**資源池重複互動」的前提上。
- 正式比賽沒有這個前提，所以相關文獻支持的是另一個方向：對**外部**擁擠做單方面最佳回應，也就是擁擠賽局中的 best response。
- 參數共享造成同質化的文獻（CDS、SePS）處理的是同場協作；這裡不適用。

---

## 8. Candidate Strategy Comparison

### 8.1 比較

| # | 候選 | 規則允許 | 作用的機制 | 證據 | 成本 | 建議 |
|---|---|---|---|---|---|---|
| 1 | 三個相同的 L1 | ✓ | 自動拿到 best-of-3；正式比賽無內部競爭 | R084／R085 機制指標 | 0 | **採用** |
| 2 | 相同 LoRA ＋ 不同 persona | ✓ | 只能透過 persona 改變行為 | L1 換 persona 一致率 0.925 ≈ 換種子 0.875–0.925（§8.2） | 0 GPU，但無效果 | 不建議作為策略手段；三個檔案相同或微調文字都無妨 |
| 3 | Greedy／Inventory-aware／Risk-aware 分工 | ✓（透過 persona） | 庫存感知：避開 S0 小的最佳 listing；風險：預算不是限制（剩 $105–229），所以 risk-aware 沒有作用點 | 模型粗估 +$8／市場（E4，L1） | 需要 LoRA 能聽 persona（目前不能） | 暫緩 |
| 4 | 不同 tie-breaking／ranking | ✓ | L1 平手時依 EV → 價格 → seller_id 字典序，這是確定性焦點 | 同 product 不同 seller 的替代品，只在 12/76 次 no_stock 存在（其中 10 次差距 ≤ $1）；平手本身少見 | 需要重新訓練 | 正式比賽中自己的複本不同場，改 tie-break 只影響與外人的碰撞；收益上界很小 |
| 5 | 不同風險偏好 | ✓ | 同 3 | 同 3 | — | 不建議 |
| 6 | 不同 LoRA／多策略 SFT | ✗ 不同 LoRA（一個 role 只能一個）；✓ 單一 LoRA 依 persona 條件化的多策略 SFT | persona-conditional 標籤，例如 greedy vs 庫存感知 | 無；需要新的 label oracle、資料、訓練、驗證 | ≥ 3–5 GPU-h ＋ 工程；截止 12/20 | 不建議（本輪） |
| 7a | buyer room 協調 | ✓（規則允許共謀） | 與其他學生協調分貨 | 無；每次發言用掉一個 tick，而回合是限制；對手是陌生學生 agent | — | 不建議 |
| 7b | 單一 LoRA 的庫存感知 SFT target（三個 persona 共用） | ✓ | 最佳回應外部擁擠：標籤改為 p̂×net 的最大者 | 模型粗估；p̂ 有選擇偏誤 | 新 SFT ≥ 3 GPU-h | 列為「之後若有時間」的研究方向，不建議本輪 |

### 8.2 L1 是否因一致的 SFT target 而讓 persona 失效

- **[程式]** L1 的訓練資料把 B0／P-AB／P-AB′ 三種 persona 輪替指派給樣本，但 target 一律來自與 persona 無關的 label oracle（`l1data.label_call`、`assign_personas`）。L1 被直接訓練成「忽略 persona」。
- **[資料]** R084（`persona_agreement.py`），同 context、同種子：

| adapter | 比較 | 一致率 [95% CI] |
|---|---|---|
| L1 | P-AB vs P-AB′（同種子） | 0.925 [0.838, 0.988]（80 對，40 context） |
| L1 | 同 persona、不同種子 | 0.875–0.925 |
| B0 | P-AB vs P-AB′（同種子） | 0.588 [0.450, 0.725] |
| B0 | 同 persona、不同種子 | 0.576–0.625 |

- **[資料]** R085 中 L1 不輸出文字（約 60 token）、只買 qty 1、全部是 `buy_listed`。
- 結論：
  - FACT：換 persona 帶來的動作變化，不大於換種子。
  - HYPOTHESIS：這是確定性 SFT target 加上 persona 輪替造成的設計結果。
  - 限制：P-AB 與 P-AB′ 本身很接近；截然不同的 persona 是否也無效，尚未測過（OPEN）。B0 的 persona 研究（R044：同 persona 一致率 0.53–0.58、跨 persona 0.48–0.51；R045 P-AB 結果高度不穩定）已顯示，persona 對 base model 的作用本來就小且不穩定。**不應重複 P-AB 那條低價值路線。**

---

## 9. Recommended Low-cost Pilot

**最便宜、最有辨識力的實驗已經做完：CPU 配位稽核（§2.1，0 GPU-h）。** 它直接回答了中心問題：正式比賽中三個 buyer 不同場，所以內部競爭不存在。本報告的建議不需要任何 GPU 實驗。

如果使用者仍想保留「persona 能否引導 L1 做庫存感知選擇」這條線，以下是最便宜的 GPU pilot（**不建議本輪執行**）：

**P-MA1：L1 persona 可引導性離線探針**

| 項目 | 內容 |
|---|---|
| Hypothesis | 加入庫存感知指示的 persona（「最佳 listing 庫存 ≤ 2 且有淨值差 ≤ $1、庫存 ≥ 3 的替代品時，買替代品」），會讓 L1 在符合條件的 context 中改選替代品 |
| Baseline | L1 ＋ 現行 persona，同 context、同種子（沿用 R084 的配對定義） |
| Variable | 只有 persona 文字 |
| Contexts | R011／R045a 中符合條件者：e2_m0 15、e0_m0 22、e1_m0 19、R011 1，共 57。限制：e0／e1 是 L1 的訓練市場，L1 在那裡已背熟標籤，會偏向「不改」 |
| Metrics | 選替代品的比例（差值，context bootstrap 95% CI）；與 baseline 的動作一致率，對照換種子的一致率 0.914 |
| Compute | 57 × 2 persona × k=3 = 342 次生成；依 R084（1,160 次 / 1.266 GPU-h）約 0.37 GPU-h，宣告 **0.5 GPU-h** |
| Success criterion | 選替代品比例差的 CI 下界 > 0（與 R084「CI 不跨 0」的既有寫法一致） |
| 解讀 | 成功只代表 persona 能改變 L1 的選擇，**不代表** surplus 會改善；surplus 驗證需要 R045 估計的約 45 個市場配置，遠超預算 |

---

## 10. Compute Budget and Stage Gate

| 項目 | GPU-h | 分段 gate | 理由 |
|---|---|---|---|
| 本研究（已完成） | 0 | — | CPU only |
| P-MA1（可選，不建議本輪） | 宣告 0.5 | 無（< 2 GPU-h，AGENTS.md 第 13 條不適用） | 單一階段離線生成，事前登記 success criterion 即可 |
| 任何「policy diversity 市場驗證」 | 不建議 | 若未來要做：**無** | 只能靠 surplus 這種高雜訊指標判斷（B0 複本 SD 約 $114），預期效果小（模型粗估 $8／市場）。依第 13 條寫「無」 |

L1 預算現況：7.458 / 12.0 GPU-h（`EXPERIMENT_PLAN_LORA_L1.md`）。本研究沒有增加任何 GPU 使用。

---

## 11. Risks and Limitations

1. **E4 只有 2 個市場**，而且是同一配置、同一種子、交換席位，所以兩次之間不是獨立的市場樣本。成對指標在 tick 內彼此相關，不做 CI。
2. **R085 的對手是 public TA**，不是正式評分 TA；正式 Phase 2 的對手主要是其他學生的 buyer，策略分布未知。外部擁擠的程度可能更高（同學多數做貪婪 SFT 時）或更低。
3. **反事實估計（§6、§6.3）是部分均衡、觀察性的**：p̂ 有選擇偏誤；忽略了之後重試；只對單方面偏離成立。
4. **best-of-3 計算（§6.4）假設 persona 分數近似常態**，SD 用 6 個 agent-market 粗估。
5. **配位結論依賴班級 ≥ 9 人**，以及 TA 使用目前 repo 的 `casting.py`。規格說明評分使用 TA 自己的引擎副本 [規格 p.40、p.61]；若 TA 改了配位規則，結論需要重查。
6. **persona 測試只比較了兩個相近的 persona**（P-AB／P-AB′）。
7. **成績上限**：phase 分數在期末會截在配分範圍。若 L1 已超過上限，額外 surplus 的邊際價值為 0；但正式錨點未知（checkpoint standings 不可得），無法判斷。

---

## 12. Decision Points for User

| # | 決策 | 選項 | 研究建議 |
|---|---|---|---|
| D1 | 三個 buyer persona | (a) 三個相同的 L1 persona；(b) 三個文字不同的 persona | **(a)**。L1 不聽 persona，(b) 沒有可測的好處，只增加維護與報告成本 |
| D2 | 是否投入 GPU 研究 policy diversity | 投入／不投入 | **不投入**。正式比賽中內部競爭為 0 |
| D3 | 是否執行 P-MA1（0.5 GPU-h） | 執行／不執行 | 不執行。只有在打算截止後繼續研究庫存感知時才有價值 |
| D4 | 外部擁擠（庫存感知 SFT target，§8.1 #7b） | 列入未來研究／放棄 | 列為報告中的「未來改進」，不在 12/20 前訓練 |
| D5 | 2 GPU-h 若可用 | 用於 R086（計畫內，約 1.2）／不用 | 優先 R086 或保留給交付；不用於多樣性 |

---

## 最終回答

**內部競爭是否為 L1 的主要瓶頸？**
不是。
- 正式比賽中，三個 buyer 被引擎分到不同市場（班級 ≥ 9 人時 0 次同場），內部競爭為零。
- 即使在 R085 這種刻意同場的配置，只輸給其他 L1 的 no_stock 只佔 16%；其他 L1 為關鍵的上界是 43%。估計的團隊損失約 $3–$34／L1 agent-market，而 L1 平均 surplus 是 $131。

**內部競爭與外部競爭哪一個更值得處理？**
外部競爭。
- 正式比賽只有外部競爭。
- R085 中 TA 是 L1 no_stock 最大的單一來源（43%），在 75% 的搶輸事件中是關鍵。
- 但即使處理外部擁擠，模型粗估的收益也很小（E4 約 $8／市場），而且單方面偏離的前提很脆弱。

**Policy Diversity 是否值得投入 GPU？**
不值得。
- 它要解決的問題（自家 buyer 互搶）在正式計分中不存在。
- best-of-3 下，三個相同的 L1 已經自動拿到「取最大值」的好處。
- 多樣性只在某個 persona 平均更高或變異明顯更大時才有幫助，而 L1 不受 persona 影響。

**是否可以只修改 Persona 就取得改善？**
就現有證據，不行。
- L1 換 persona 的動作一致率是 0.925，與換種子相同。
- L1 的訓練設計本來就讓它忽略 persona。
- 過去 P-AB 系列也顯示 persona 的效果小且不穩定。

**最便宜且最有辨識力的實驗是什麼？**
已完成的 CPU 配位稽核：0 GPU-h，結論是決定性的。如果要測 persona 能否引導 L1，最便宜的是 P-MA1 離線探針（宣告 0.5 GPU-h），但它只能回答「能否改變選擇」，不能回答 surplus。

**如果只有 2 GPU-h，建議如何使用？**
不用在 policy diversity。優先給 L1 計畫內的 R086（R045b 一次性 held-out，約 1.2 GPU-h），用來確認要提交的 L1 本身沒問題；剩餘保留給交付與重跑風險。

**依任務要求：沒有足夠證據支持策略多樣化，建議保留三個相同的 L1 Buyer。**
