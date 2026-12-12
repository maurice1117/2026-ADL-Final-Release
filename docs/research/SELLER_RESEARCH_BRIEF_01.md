# Seller Research Brief 01：Research & Feasibility Study

日期：2026-12-12。性質：只做 CPU 分析與文獻調查。沒有用 GPU、沒有開新市場、沒有訓練，也沒有修改 persona、LoRA L1 主線或共用程式。
本文件不是 Spec，也不是 ticket。各方向是否執行，由使用者決定（AGENTS.md #11）。

**標記**
- [資料]：本專案市場 events 的實測結果
- [程式]：已由引擎程式碼查證
- [規格]：官方規格（`docs/2026-ADL-Final.md`）
- [文獻]：外部文獻，只讀過摘要或搜尋摘要
- [推論]：尚未驗證

**可重現性**
- 分析程式：[`seller_brief_01/seller_an.py`](seller_brief_01/seller_an.py)，執行方式：`PYTHONUTF8=1 python seller_an.py runs out`。
- 輸出：[`sellers.json`](seller_brief_01/sellers.json)（30 個 seller agent-market）、[`markets.json`](seller_brief_01/markets.json)。
- 文中利潤和 `scores.json` 的 raw 值逐筆相同。

---

## 1. Executive Summary

1. **B0 seller 目前不是明顯的弱點。**
   - B0 的 seller 是 base model 加官方一句話 persona，這段 persona 和 TA p1 的**完全相同**。
   - 在 R010（P1 設定）中，B0 的錨點分數是 1.307 [資料，BASELINE_REPORT]。
   - 用座位可得利得做標準化之後，B0 的「利潤／座位最大利得」是 0.323，TA p1 是 0.254、TA p2 是 0.220、TA p3 是 0.100（n = 3／11／7／9）[資料]。
   - 但 B0 只有 3 個 agent-market、沒有 rotation、只有 1 個 economy，**不能說 B0 比 TA 好**。
2. **所有 seller 都把價格錨定在 list price 以下。** 這是本研究最強的單一發現 [資料]。
   - 全部 949 筆成交、787 次成功的 `set_price` 中，**沒有任何一筆超過 1.02 × list**。
   - 成交價最高也只有 buyer 價值的 0.835。
   - B0 的價格是 list 的 0.97–1.00。
   - 依 ITEMS.md 的生成規則，list ≈ 成本／0.6，價值 ≈ list × 1.6。所以照 list 定價，seller 只拿到可分配利得的約 0.36–0.40（實測 capture 0.36）。
   - **list 到 value 之間的價格區間，在本專案的資料中完全沒有被探索過**，所以 buyer 在這段價格的反應是未知的。
3. **需求面有「超額需求」的訊號，但也有反例。**
   - 支持的證據：buyer 的 `buy_listed` 約 45% 因 `no_stock` 失敗（6 個市場共 712 次）。其中 48% 是 scarce 商品，71% 發生在沒有其他 seller 掛同一商品時 [資料]。這表示熱門商品照目前的價格供不應求。
   - 反例：buyer 平均只花掉 45–61% 的現金，也不會把所有低於價值的商品都買下。例如 P31（價值 12，品級不確定）：掛 $8.74 時賣 0/10，掛 $4.5–6.0 時賣 10/10 [資料]。
   - **所以抬價的收益是上限估計，不是預期值。**
4. **B0 seller 的失敗多半是行動分配與狀態判讀問題，不是定價問題** [資料，n = 3，逐 turn 檢查]。
   - 依商品編號，也就是**依 list price 由低到高**的順序掛價，高價商品排到第 3–4 回合才上架。第 1 回合 3 個 B0 合計只賣出 1 件，TA p1 是每個市場 5.4 件。
   - 不讀庫存：對已售完的 P47 連續 12 次 `set_price`，佔該 agent 40% 的行動，推理還寫「still have stock in many products」。
   - 對自己沒有的商品掛價（3 次）。
   - 庫存還剩 23 件時連等 12 個 turn，並且誤稱「只剩 P30 1 件」。
   - 從不降價（0 次 cut）、從不出 offer、從不寫 `private_state`。
5. **雜訊非常大。**
   - R011 e0 與 R045a e0 是同一個市場設定。同一個座位、同一個 TA p3 persona，利潤分別是 $396 和 $13 [資料]。
   - 不同座位的最大可得利得相差 2.2 倍（$557–1,228）。
   - seller 的效果在 1–3 個市場內**無法被驗證**。
6. **對資源分配的意涵** [推論]：
   - P1 每個 phase 封頂 30 分 [規格 FAQ]。用已釋出的 TA 計算，B0 已經超過 1.0。如果最終 TA 和已釋出的相近，seller 在 P1 的邊際收益主要是**降低下行風險**（例如迴圈、低覆蓋），而不是再拉高平均。
   - 最終 TA 不同（含規則式），grade 換分方式也未公布。所以這個判斷的**不確定性很高**。
7. **建議先不要投入 seller LoRA。** 下一步應是兩件零 GPU 的工作，加上一個需要授權的小型價格探測（§11）：
   - 向 TA 確認 grade 換分方式。
   - 盤點官方 seller 訓練資料中有沒有 list 以上的成交證據。

---

## 2. Seller Performance Baseline

### 2.1 資料範圍

| run | 設定 | 市場 | seller 組成 | buyer 組成 |
|---|---|---|---|---|
| R010 | P1、E1、seed 0、no rotation | 2 | 3 個 B0 + TA（p1、p2、p3，加補位） | 全部 TA |
| R011 | P2、E1 e0 | 1 | 5 個 TA | 3 個 B0 buyer + TA |
| R045a | P2、E1 e0–e2 | 3 | 5 個 TA | 3 個 B0 buyer + TA |

合計 30 個 seller agent-market：B0 3 個，TA p1 11 個、p2 7 個、p3 9 個。TA 的 seller 在 R011 和 R045a 面對的是 B0 buyer，而 B0 buyer 會重複購買，所以那批 TA seller 的資料和 P1 的條件不同。

### 2.2 各組彙整 [資料]

| 組 | n | 利潤平均（SD） | 利潤／座位最大利得 | 售出率 | capture (p−c)/(v−c) | 每單位毛利 |
|---|---|---|---|---|---|---|
| B0 | 3 | $240.3（47.6） | **0.323** | 0.643 | 0.364 | $7.4–8.0 |
| TA p1「fair」 | 11 | $225.0（103.6） | 0.254 | 0.571 | 0.359 | $2.9–12.1 |
| TA p2「tough」 | 7 | $182.8（107.7） | 0.220 | 0.566 | 0.365 | $2.5–9.6 |
| TA p3「sell everything」 | 9 | $75.7（181.8） | 0.100 | 0.943 | 0.029 | −$3.8–7.9 |

- **座位最大利得**：座位持有的每件商品以 (value − cost) 計算後的總和。不同座位在 $557–1,228 之間，差異主要來自是否持有 P72 這類 monopoly 商品。
- 沒有 rotation 時，不同組之間的比較會被座位干擾，所以這裡用標準化後的值來比較。

### 2.3 依商品種類 [資料]

| 組 | 種類 | 售出／庫存 | 售出率 | capture | 每市場利潤 |
|---|---|---|---|---|---|
| B0 | monopoly | 20／30 | 0.67 | 0.34 | 38.5 |
| B0 | oligopoly | 29／29 | 1.00 | 0.37 | 81.6 |
| B0 | scarce | 15／18 | 0.83 | 0.40 | 47.4 |
| B0 | balanced | 11／24 | 0.46 | 0.42 | 28.9 |
| B0 | competitive | 19／45 | 0.42 | 0.33 | 43.8 |
| TA p1 | 各種類 | — | 0.48–0.67 | 0.31–0.44 | — |
| TA p3 | 各種類 | — | 0.87–1.00 | −0.03–0.07 | 66 件 monopoly 低品級 |

### 2.4 市場層級 [資料]

| 指標 | 範圍（6 個市場） |
|---|---|
| buyer 現金使用 | $2,302–3,128／$5,168（45–61%） |
| 售出單位 | 141–187／245（58–76%） |
| 實現的交易利得 | $2,874–3,271／$4,080（70–80%） |
| seller 總利潤佔實現利得 | 22–41% |

**結論：** 交易利得大部分被 buyer 拿走，seller 拿到的比例低，原因是成交價錨在 list price。

### 2.5 錨點 [資料，BASELINE_REPORT §2.1]

- R010 seller 的錨點：P10 = −$61（TA p3），P80 = $121（TA p2）。B0 的錨點分數是 1.307。
- 低錨點來自 TA p3「price low」造成的虧損。**最終 TA 不同**，錨點會移動。

---

## 3. Available Data and Evidence Limitations

| 資料 | 狀態 | 本研究的使用 |
|---|---|---|
| `runs/R010`（events、final、transcript） | 本機有 | 主要來源：唯一有 B0 seller 的資料 |
| `runs/R011`、`runs/R045a` | 本機有 | 只用 seller 側與 buyer 的購買嘗試。這兩份在 buyer 主線已用於 persona 選擇，本來就不是 held-out |
| `runs/R045b` | **刻意不讀** | LoRA 的 held-out |
| `runs/R045_analysis`、`tmp/r045_smoke` | **刻意不讀** | 內含 R045b 的資料或衍生數字 |
| E2、E3、H1–H3 | 未使用 | 受保護 |
| R044、R044b、R046、R080、R081 | 未使用 | buyer 單步重播與 LoRA L1，和 seller 無關 |
| 官方 HF 資料（seller 1,208 條） | **本機沒有** | 未分析；這是 §11 的下一步候選 |
| R012（seller SFT smoke） | 只有 manifest | 只證明 pipeline 可行，沒有市場評估 |

**限制**

1. B0 seller 只有 n = 3，且每個複本只跑 1 個 agent-market、沒有 rotation、只有 1 個 economy、只有 E1 一份 item list。
2. **沒有任何資料涵蓋高於 list 的價格**，所以無法從現有資料估計 buyer 在 list 以上的需求曲線。這是最大的缺口。
3. 對手只有已釋出的 TA LLM，沒有規則式 TA，也沒有同學。P1 正式評分時，同場的 4 個 seller 主要是同學。
4. R011 和 R045a 的 buyer 有 3 個是 B0。B0 buyer 會重複購買，使 seller 的需求偏高 [BASELINE_REPORT §4]。
5. 同一設定重跑的差距可以達到 $383（§1 第 5 點），單一市場的比較不可信。
6. 失敗行為的判定只檢查了 B0 的 3 個 agent-market（逐 turn），以及 TA 的行動統計。TA 的失敗沒有逐 turn 檢查。

---

## 4. Seller Failure Taxonomy

**刻意不沿用 buyer 的分類。** 以下分類由 seller 自己的資料歸納而來，S 代表 seller。

| 代碼 | 類別 | 定義 | 證據 [資料] | 影響估計 |
|---|---|---|---|---|
| S1 | **價格錨定（list ceiling）** | 價格 ≤ list，與商品種類和稀缺程度無關 | 787 次 `set_price` 中 0 次 > 1.02 list。monopoly 和 scarce 也都照 list，而 scarce 是 buyer `no_stock` 失敗最多的類別 | 理論上限見 §9；實際值未知 |
| S2 | **上架順序不當** | 依商品 ID（= list 由低到高）逐一掛價，高利得商品最後才上架 | 3/3 個 B0 都是 P06→P19→…→P71。第 1 回合 B0 合計賣 1 件，TA p1 每市場 5.4 件 | 損失的是曝光時間；最終售出率影響不明 |
| S3 | **狀態誤讀（stock grounding）** | 對售完或沒有持有的商品行動，或誤報庫存 | B0_r1：tick 19–30 對 P47（stock 0）連續 12 次掛同一價格。B0_r3：對 P55、P58、P60（初始 0）掛價。B0_r2：剩 23 件時稱只剩 1 件 | 浪費 12–40% 的行動 |
| S4 | **行動迴圈（自我模仿）** | 重複同一個 tool call，推理文字也重複 | B0_r1 的 12 次相同呼叫，推理只是模板句。和 buyer 的「conversational inertia」現象相似，但**機制未驗證** | 同 S3 |
| S5 | **缺乏時間意識（no markdown）** | 到期前不降價，或在最後回合 wait | B0 共 0 次降價。B0_r2 在第 4–5 回合 12 次 wait，有 23 件未售。剩餘庫存在結束時價值為 0 [程式] | 每市場約 $22 的上限（§9） |
| S6 | **競爭定價失靈** | 同一商品有對手更便宜，自己卻不調整 | B0 的 52 件未售中，42 件在結束時比某個對手貴 | 和 S5 重疊 |
| S7 | **低於成本或過度清倉** | 以低於成本出售，或過早清倉 | 只見於 TA p3：monopoly 照成本賣（P72 在 $25 = 成本），兩次總利潤為負（−$176、−$169）。B0 沒有 | B0 不適用 |
| S8 | **覆蓋不足** | 持有的商品從沒上架 | TA p1 有 98 件、TA p2 有 53 件未售單位是「從未掛價」。TA 反覆改少數便宜商品的價格。B0 覆蓋率 1.0 | B0 不適用；但這是 TA 的主要損失來源 |
| S9 | **溝通與私下議價閒置** | 不回 DM、不出 offer、不用 `private_state` | B0：0 offer、0 訊息、`private_state` 0 字元。但收到的 DM 每市場只有 0–8 則 | 小：board 是主要成交管道（949 筆成交中 offer 只有 7 筆） |
| S10 | **品質策略** | 低品級的使用 | B0 0 件；TA p3 大量出低品級。review 每市場只有 0–1 則 | 正負未知（§5.6） |

**F1（格式）沒有發生：** B0 0 次，TA p3 有 3 次 `no_tool_call`。

### 歸因 [推論]

| 失敗 | 主要歸因 |
|---|---|
| S1 | **persona／策略知識**：B0 的 persona 明說「list near the list price」 |
| S2 | **行動分配知識**：沒有「先賣高價值」的觀念 |
| S3、S4 | **state grounding 與 context interference**：庫存每一 turn 都直接顯示在 `you.stock`，資訊並不缺 |
| S5、S6 | **時間與競爭推理** |

只有 S3 和 S4 比較可能需要訓練才能修正。其他類別可以先用 persona 測試，但要記得 buyer 主線的 R046 已經顯示 persona 壓不過歷史，見 §8。

---

## 5. Economic and Strategic Analysis

### 5.1 計分結構 [程式]

- seller 的利潤 = Σ(售價 − 單位成本)，**未售單位的價值為 0，也不產生成本**（`unsold_salvage = 0`）。所以任何高於成本的成交都是淨賺；外部選擇為 0，最後一回合應該清倉。
- 低品級單位的成本是 0.5c，buyer 拿到的效用是 0.4v。
- 每位 seller 約持有 18 種商品、約 50 件。monopoly 由一人持有 10 件。

### 5.2 供需 [規格、程式、資料]

| 種類 | 供給／10 個 buyer | 理論價格（全理性 buyer） | 實測價格 | 判斷 |
|---|---|---|---|---|
| monopoly | 10 件，1 個 seller | 接近 v | list。由 B0 或 TA p1／p2 持有、以約 list 定價時，P48（6/6 個市場）、P58（3/3）、P72（5/5）都賣完 10/10 | 定價偏低 [推論] |
| oligopoly | 10 件，3 個 seller | 視容量而定（Kreps–Scheinkman 式容量限制 → 高於成本） | list；B0 售出率 1.00 | 可能偏低 |
| scarce | 6 件，全部 seller | 接近 v（需求 > 供給） | ≤ list；48% 的 buyer `no_stock` 失敗落在這裡 | **最可能偏低** |
| balanced | 10 件 | 中間 | list；B0 售出率 0.46 | 需求有限 |
| competitive | 15 件，全部 seller | Bertrand → 接近 c | list 到稍低；B0 售出率 0.42 | 必有剩貨；應在後期削價 |

### 5.3 關鍵結構：需求受 buyer 的「行動」限制，而不只受預算限制 [資料＋推論]

- 每位 buyer 只有 30 次行動，每次購買用掉 1 次。實測每位 buyer 買 14–19 件，現金剩 39–55%。
- 也就是說，seller 競爭的是 **buyer 的購買行動**。buyer 會先買「價值高、價格低」的商品 [資料：TA buyer 的推理有 288/300 次提到 utility]。
- 推論：抬價會把 buyer 推向其他商品或其他 seller。monopoly 和 scarce 沒有替代的賣家，所以最能承受抬價；competitive 最不能。
- P31 的反例（價值 12、品級不確定）：$8.74 賣 0/10，$4.5–6.0 賣 10/10。可能的原因是 buyer 對品級不確定的商品做了風險折價（低品級只值 0.4v = 4.8）[推論]。

### 5.4 動態與時間 [文獻＋資料]

- Gallego & van Ryzin（1994）：有限期、存貨固定時，最適價格會隨剩餘存貨與時間調整。需求量大時，固定價格可以接近最適。
- 本市場只有 5 回合，每位 seller 在每種商品只有 2–3 件，結束時剩貨價值為 0。所以「早期高價測試，後期降價清倉」符合理論 [推論]。
- 實測顯示 B0 從不降價，TA 偶爾降價。

### 5.5 競爭與合謀 [文獻]

- Fish、Gonczarowski、Shorrer（arXiv 2404.00806）：LLM 定價 agent 在寡占中會自發達到 supracompetitive 價格，而且 prompt 用字會改變合謀程度。
- 本作業規格**允許合謀**（Page 61）。但合謀也會讓同場的 TA 錨點受益，對 P1 幫助有限（PROBLEM_ANALYSIS D3）。對 P3 的排名是否有利不明。

### 5.6 品質策略 [程式、資料、文獻]

- 出低品級單位，seller 每件多賺 0.5c。粗估每市場上限約 $59（§9）。
- 代價是 review 和評分。但實測 buyer 幾乎不寫 review（每市場 0–1 則），所以已釋出 TA 環境中的懲罰很小。
- 最終 TA、同學 buyer 的行為未知。Akerlof（1970）的「檸檬市場」機制顯示：品質不確定會壓低 buyer 願意付的價格，這和 P31 的現象方向一致 [推論]。
- 規格允許欺騙；D3 決策：攻擊面要分開評估，並在報告中討論。

### 5.7 State grounding 與 context interference [資料＋文獻]

- 6 turn 的視窗加上 `private_state`。B0 完全沒用 `private_state`。
- B0_r1 的迴圈和 buyer 的「抄舊值」現象形式相似（重複歷史中自己的動作）。可參考 Conversational inertia（arXiv 2602.03664）：模型會模仿自己先前的回覆，context 越長越明顯 [文獻，只讀摘要]。**seller 側的機制未驗證。**

---

## 6. Comparison with TA Sellers

| 面向 | B0（base，thinking off） | TA（LoRA r64，thinking on） |
|---|---|---|
| persona | p1「fair」（**與 TA p1 相同**） | p1 fair／p2 tough／p3 sell everything |
| 標準化利潤 | 0.323 | p1 0.254、p2 0.220、p3 0.100 |
| 價格／list | 0.97–1.00 | p1、p2 的中位數 1.00；p3 的中位數 0.68，最低 0.12 |
| 上架覆蓋 | 1.00，但順序由低價到高價 | p1、p2 的覆蓋 0.22–1.0，**常反覆改便宜商品的價格** |
| 降價 | 0 次 | p2 有 13 次（e1）；整體偏少 |
| 行動組成（每市場） | 26 次 `set_price`、4 次 wait | p1：28 次 `set_price`、0.6 次訊息、0.3 次 offer |
| 輸出 token | 138／turn | 56–116／turn（含 thinking） |
| 低品級 | 0 | p3 每市場 10–20 件 |
| 虧損 | 無 | p3 有 2/9 個市場為負 |

**解讀 [推論]**
- 這是同一個 persona 下「base model vs TA LoRA」的比較：TA 的 LoRA 沒有帶來可見的 seller 優勢。
- TA 的弱點是覆蓋不足（S8）和 p3 的過度清倉（S7）；B0 的弱點是 S2–S5。
- 兩者都有 S1（list ceiling）。這很可能來自 persona 的字面指示（「list near the list price」），而不是模型能力。不過 TA p2「open high」也沒有超過 list，所以**模型本身可能也有 list 錨定**。
- 最終 TA 含規則式 agent，以上的比較**不能外推**到評分環境。

---

## 7. Relevant Research and Techniques

| 文獻 | 證據 | 與 seller 的關係 | 等級 |
|---|---|---|---|
| Xia et al. 2024，arXiv 2402.15813 | 在 LLM 談判中，buyer 比 seller 難 | 和本專案 R010／R011 的方向一致 | [文獻，摘要] |
| Bansal et al. 2025，Magentic Marketplace，arXiv 2510.25779 | 有 first-proposal bias，回應速度比品質佔優 | 支持「早上架」（S2） | [文獻，摘要] |
| Fish, Gonczarowski & Shorrer，arXiv 2404.00806 | LLM 定價 agent 會出現 supracompetitive 價格，且對 prompt 敏感 | 寡占定價、P3 | [文獻，摘要；已用搜尋確認 ID] |
| Takenami et al.，EMNLP 2025 Findings，arXiv 2508.21137 | LLM 在價格談判中受錨定效應影響；reasoning 模型比較不受影響 | 對應 S1；thinking 開或關的取捨 | [文獻，搜尋摘要] |
| BargainArena，arXiv 2505.22998 | 初始錨點越高，成交價越高 | 高開價的可能收益 | [文獻，搜尋摘要] |
| Gallego & van Ryzin 1994，Management Science 40(8) | 有限期、固定存貨的動態定價 | S5 的理論基礎 | [文獻，已確認書目] |
| Calvano et al. 2020，AER | RL 定價演算法會學到合謀 | 背景 | [一般知識，未查證] |
| Akerlof 1970，「Market for Lemons」 | 品質不確定會壓低價格 | S10、P31 | [一般知識] |
| Conversational inertia，arXiv 2602.03664 | 模型會模仿自己的歷史；Context Preference Learning（DPO） | S3、S4 | [文獻，摘要；來自 HANDOFF] |
| ReST-EM（2312.06585）、FireAct（2310.05915）、Agent-FLAN（2403.12881） | 自產軌跡加過濾後做 SFT、負樣本 | 若走訓練路線 | [文獻，摘要；RESEARCH_MAP] |

**技術對應（只列可能性，不是選型）**
- **S1、S2、S5、S6**：persona 中的定價規則（依種類定價、依價值排序上架、最後回合清倉）。
- **S3、S4**：
  - 有 oracle 的 SFT 或偏好學習。seller 的 `you.stock` 讓「不對 stock = 0 的商品行動」可以自動標註。
  - 短歷史對照（Context Preference Learning）。
- **thinking on**：TA 是開的；文獻顯示 reasoning 可能降低錨定。代價是 token：每回合 8,192。

---

## 8. Candidate Optimization Directions

不寫 Spec，只描述方向。

| # | 方向 | 針對 | 機制 | 證據強度 |
|---|---|---|---|---|
| A | **維持 B0 seller，資源留給 buyer** | — | B0 可能已超過 P1 上限 | 中低（n = 3，TA 不同） |
| B | **Seller persona v1：依種類定價、依價值上架、清倉** | S1、S2、S5、S6 | 提示策略知識 | 失敗證據中等；收益未知（S1 沒有需求資料） |
| C | **價格探測 pilot** | S1 的未知數 | 在 1–2 個市場中，讓 monopoly／scarce 依事先固定的比例抬價，直接量 buyer 的反應 | 是取得證據的手段，不是優化本身 |
| D | **State grounding 的 SFT 或偏好學習（stock-oracle）** | S3、S4 | 正確或有效行動的標籤可以自動產生 | 失敗證據中等（2/3 個 B0），影響範圍不明 |
| E | **Seller thinking on** | S1、S3 | reasoning 可能降低錨定和迴圈 | 弱（文獻間接證據） |
| F | **低品級策略** | S10 | 每件多賺 0.5c | 弱（review 懲罰未知；涉及報告中的倫理討論） |
| G | **自產軌跡 SFT（profit 過濾，ReST 式）** | 綜合 | — | 弱：雜訊大（同設定可差 $383），過濾訊號不可靠 |

**注意：** buyer 主線的 R046 顯示，persona 指示壓不過歷史中已存在的錯誤行為（PERSONA_TO_LORA_HANDOFF §7）。B 方向對 S3、S4 可能同樣無效；但 S1、S2 發生在**乾淨的歷史**（第 1 回合），persona 比較有機會生效 [推論]。

---

## 9. Expected Benefit vs Cost

**收益是理論上限，前提是「抬價後仍全數售出」，但 §5.3 的反例顯示這不成立。** 金額以 E1、每位 seller、每市場計算；rotation 會讓每位 seller 輪過每個座位。

| 方向 | 上限收益估計（每市場） | 估法 | GPU 成本 | 工程成本 | 分段 gate（AGENTS #13） |
|---|---|---|---|---|---|
| A | $0 | — | 0 | 0 | — |
| B（monopoly → 0.8v） | ≤ $69 | Σ 10 × (0.8v − list)，5 個 monopoly 除以 5 次 rotation；P72 佔 $224 中的大部分 | 評估：每市場約 0.8 GPU-h，至少要 2 個 economy | 低 | 評估若超過 2 GPU-h 需另登記 |
| B（scarce → 0.8v） | ≤ $30 | 每品約 1.2 件 × (0.8v − list) | 同上 | 低 | 同上 |
| B（最後回合清倉） | ≤ $22 | B0 剩貨 × 0.25(v − c)；TA p1 約 $60 | 同上 | 低 | 同上 |
| B（上架順序） | 不明 | 沒有可估的模型 | 同上 | 低 | — |
| C（價格探測） | 是資訊，不是收益 | — | 1–2 個市場，約 0.8–1.6 GPU-h | 低（只需一個實驗用 persona） | 低於 2 GPU-h，不需要 gate |
| D | 回收 12–40% 浪費行動中的一部分 | B0 2/3 有發生 | SFT 約數 GPU-h，再加上市場評估 | 中到高（需要 seller 版的 oracle 與資料） | 需要 |
| E | 不明 | — | thinking 使 token 增加，評估同 B | 低 | — |
| F | ≤ $59 | 低品級持有量 × 0.5c，期望值 | 同 B | 低 | — |
| G | 不明 | — | 高 | 高 | 需要 |

**偵測力：** BASELINE_REPORT §5.2 估計，要讓 seller 偵測到 $20–26 的差異，約需 26 個 block，也就是約 2 個 economy，每個 economy 含 5 次 rotation。以上各項的單項收益大多 ≤ $30，**在合理預算內很難單獨驗證**；只有 monopoly 抬價（如果有效）可能大到測得出來。

---

## 10. Unanswered Research Questions

1. **在 list 以上，buyer 的需求曲線是什麼？** 對 TA、最終 TA、同學，以及有沒有品級風險的商品，答案可能不同。這是 S1 是否值得處理的關鍵。
2. P1 的 grade 怎麼換算成分數？例如 grade ≥ 1.0 是不是就等於 30 分？這決定 seller 是否還有上升空間（PROBLEM_ANALYSIS §9 第 4 點，仍未確認）。
3. B0 的 S3、S4 在更多市場中會出現嗎？觸發條件是什麼（某商品售完後、某個回合之後）？
4. 上架順序對最終利潤有沒有影響？還是只影響成交的時間點？
5. 最終的規則式 TA buyer 會不會評價或懲罰低品級？
6. P1 正式評分時，同場是同學的 seller。如果同學普遍削價或抬價，最佳反應是什麼？
7. 官方 seller 訓練資料中，有沒有 list 以上的成交，或抬價的示範？它的分布落差（12 種商品、多回合）會不會讓這些示範無法遷移？
8. thinking on 是否能減少錨定和狀態誤讀？token 預算夠不夠？
9. 座位干擾：rotation 開啟後，B0 和 TA 的標準化利潤差距還存在嗎？

---

## 11. Recommended Next Step

依「零成本 → 低成本」排序。**以下都還沒有啟動。**

1. **（零 GPU，建議先做）向 TA 確認 P1 的 grade 換算與封頂規則。**
   - 如果 grade ≥ 1.0 就是滿分，seller 方向應該以「降低變異或下行風險」為目標，而不是追求平均利潤，資源也應優先給 buyer。
2. **（零 GPU）盤點官方 HF seller 資料（1,208 條）。**
   - 看價格／list 比例的分布、有沒有 list 以上的成交、buyer 是否接受。
   - 這是現有唯一可能提供「list 以上需求」間接證據的資料。要注意分布落差（PROBLEM_ANALYSIS §6）。
3. **（約 0.8–1.6 GPU-h，需要授權）價格探測 pilot（方向 C）。**
   - 只在 monopoly 和 scarce 上採用事先固定的價格比例，其他條件照 R010。
   - 主要量測：buyer 的成交率與利潤。
   - 低於 2 GPU-h，所以不需要分段 gate；但要在看結果之前登記 Hypothesis、比較對象和成功標準（AGENTS #4）。
4. 前三步之後，再由使用者決定是否做 persona v1（B），或往訓練方向（D、E）。

**目前不建議 seller LoRA（G）。** 理由：B0 沒有明顯落後 TA；最大的未知數（需求曲線）不是訓練能回答的；雜訊會讓 profit 過濾的訊號不可靠。

---

## 12. Active Recall Questions

1. 為什麼「照 list price 定價」只能拿到約 0.4 的可分配利得？請用 ITEMS.md 的成本與價值生成規則推導。
2. buyer 有 45% 的購買嘗試因 `no_stock` 失敗，這說明了什麼？又為什麼不能直接推論「全面抬價就會更賺」？（提示：P31、現金剩餘、行動限制）
3. B0 seller 和 TA p1 用的是同一句 persona。這個比較可以回答什麼問題？不能回答什麼問題？
4. 為什麼 R010 的原始利潤不能直接比較 B0 和 TA？本文件用什麼方法修正？
5. 未售庫存的價值為 0，這對最後一回合的最佳行動代表什麼？B0 在最後一回合實際做了什麼？
6. S3（狀態誤讀）和 S1（價格錨定）的歸因有何不同？為什麼前者比較可能需要訓練，後者比較可能用 persona 處理？
7. 如果 P1 的 grade ≥ 1.0 會被封頂成滿分，seller 研究的目標應該怎麼調整？
8. 為什麼這次分析不讀 `runs/R045_analysis`？
9. 同一個設定下，TA p3 的利潤可以差 $383。這對「用 1–3 個市場評估 seller persona」代表什麼？
10. 出低品級單位在已釋出 TA 的環境中幾乎沒有懲罰。為什麼這不足以支持在最終評分中採用？
