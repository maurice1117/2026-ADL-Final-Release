# L1 Generalization, Robustness & Data Quality — Research Brief 01

狀態：研究報告（CPU only；未啟動 GPU、生成或新市場）。日期 2026-12-16。
範圍：Research Task C。只讀 R081 資料集、R084 生成、R085a/b 市場事件、item list；**未讀 R045b、`runs/R045_analysis`、E2／E3／H1–H3 或任何封存資料**。R085 只用於描述，未用於建立訓練樣本或調整模型。
腳本與輸出：`.scratch/l1-generalization-research/`（`audit.py`、`audit_extra.py`、`audit_extra2.py`、`out/*.json`）。重算方式見 §13。

標記：**[事實]** 由本次腳本或既有紀錄直接算出；**[解釋]** 可能的解釋；**[未知]** 尚未回答；**[估]** 成本估計。

---

## 1. Executive Summary

1. **訓練資料在「economy 層級」的多樣性 n = 1。** [事實] train（R011 e0_m0、R045a e0_m0、e1_m0）與 val（R045a e2_m0）全部使用 `items_example.json`：同一組 24 個商品、同一張效用表、同一組 6 個品質會變的商品、同一個預算 $516.81、同一組 TA seller。882 筆訓練樣本只對應約 89 種盤面（市場 × 時刻），因為同一時刻 10 位 buyer 看到同一個盤面。val 的離線結果（R084：D = 0、V = 1）因此只能說明「在訓練用的那個 economy 上學會了 oracle」，不能說明可攜性。

2. **新 economy 上 L1 的決策品質明顯下降，但多數錯誤代價小。** [事實] 以同一個 oracle 對 R085（E4）L1 的 180 個實際決策重算：選中 oracle 商品的比例 0.611（agent cluster CI [0.583, 0.628]），離線 val（R084，L1，persona B0）為 0.886。依 top-2 收益差分層後，差距集中在收益差 < $3 的困難決策（E4 0.26–0.45 vs val 0.83–1.00）；收益差 ≥ $3 時兩者接近（0.84–0.86 vs 0.89–0.91）。平均 regret E4 $1.60、val $1.16；B0 在 E4 是 $9.98。L1 在 E4 的 D、qty > 1、不在效用表的購買仍然全部是 0。

3. **最大的已驗證泛化問題：品質折扣沒有轉移到新 economy。** [事實] 在「品質折扣會改變最佳選擇」的情境中，L1 在 val 選了 oracle 74／84 次（只 2 次照未折扣規則）；在 E4 只選了 oracle 7／46 次，照「不折扣」規則 32／46 次。L1 在 val 的購買只有 0.7% 是品質會變的商品，在 E4 是 25.9%（45／174），連兩個 economy 都標為品質會變的 P27 也照買。訓練資料中，品質折扣改變決策的 207 個情境全部只涉及 6 個商品 ID（P62、P65、P58、P27、P31、P22），「看 `quality_varies` 旗標」與「記住這 6 個 ID」在訓練資料裡完全無法區分。[解釋] L1 很可能學到的是跟特定商品／數值綁定的折扣，而不是讀取旗標的通用規則（causal confusion 的典型形式，見 §7）。

4. **但這個「錯誤」的實際代價取決於一個未知量：正式 TA seller 給低等級貨的比例。** [事實] oracle 的折扣係數 0.586 來自 R011 TA seller 的實測低等級比例 0.69；R085 實際交易的低等級比例只有 0.31／0.19（48／37 筆）。若改用 0.85（對應約 25% 低等級），L1 在 E4 的 regret 由 $1.60 降到 $0.44，比它在 val 的 regret 還低。換言之，L1 在 E4 的「不折扣」行為在 E4 碰巧不吃虧。在正式評分中是否吃虧，取決於正式 TA seller 的品質策略，目前沒有資料。

5. **第二個已驗證但頻率低的問題：binding offer（`accept_offer`）幾乎沒學到。** [事實] 訓練資料只有 4 筆有 offer 的情境。R084 中 5 個有 offer 且 offer 是 oracle best 的 context，L1 只在 1 個 context（3／15 次生成）接受，其餘 4 個 context 每次 regret $16.7–$28.7。這 5 個 context 只來自 2 位 TA buyer，樣本很小。R085 中 L1 沒有收到任何 offer，所以市場驗證完全沒有測到這一點。

6. **已有反證或證據不支持的 shortcut：** board 位置偏好（標籤與 L1 選擇在盤面五等分位均勻分布）；「歷史中出現過的商品就不買」（R084 探針 0.926，已完成，不重做）；seller ID 記憶（val 有 22% 的盤面 listing 來自訓練沒見過的 `ta_seller_p2_2`，L1 對該 seller 為 oracle best 的情境命中 0.87）；固定 qty = 1（在規格的單件效用 economy 中是正確策略，不是 shortcut）。

7. **建議：保留 L1 作為提交候選；不建議在 12/19 前重新訓練。** 若使用者想再投入 GPU，最值得的是一個約 0.5–0.8 GPU-h 的反事實離線測試（品質旗標翻轉＋數值重配），用來確定問題 3 的機制，並為 L2 的資料設計提供依據；它不會改變 12/19 前的提交決策，除非使用者另有規則。

---

## 2. Dataset Audit

### 2.1 來源與有效樣本量 [事實]

| 項目 | train | val |
|---|---|---|
| 樣本 | 882 | 297 |
| 市場 | 3（R011 e0_m0 293、R045a e0_m0 289、R045a e1_m0 300） | 1（R045a e2_m0） |
| agent-market | 30（單一最大占比 3.4%） | 10（最大 10.1%） |
| owner | TA 615、B0 267 | TA 207、B0 90 |
| persona | B0 296、P-AB 294、P-AB′ 292 | 102／98／97 |
| item list | `items_example.json`（24 個商品） | 同左 |
| 預算 | 全部 $516.81 | 全部 $516.81 |
| 每市場 buyer 數 | 10 | 10 |
| 不同盤面（seller, 商品, 價格）組合 | **89** | 30 |
| 不同 oracle 決策輸入（候選集＋效用表＋現金） | 783（99 筆重複） | 264（33 筆重複） |

有效樣本量要分三個層級看：
- **決策層級**：783 個不同的決策輸入，對「讀效用表、算淨值」這個能力而言樣本量足夠。
- **盤面層級**：約 89 個不同盤面，大約等於 3 個市場 × 30 個 turn。同一個 turn 的 10 位 buyer 共享盤面，只差在現金與已購買的商品，樣本間高度相關。
- **economy 層級**：**1**。所有樣本共用同一組商品 ID、效用值、品質旗標與 seller 價格策略。這是泛化風險的主要來源。

### 2.2 標籤 [事實]

- 以本次獨立重寫的 oracle 重算 1,179 筆標籤，與 R081 完全一致（0 筆不符）。
- 動作分布：train `buy_listed` 854、`accept_offer` 4、`wait` 24；val 278／9／10。所有 `buy_listed` 都是 qty = 1。
- 標籤商品：train 20 種（最多的 P67 占 13%，熵 3.94 bits）；val 16 種，全部在 train 出現過。
- 標籤 seller：train 5 種 seller 分布平均；val 有 74 筆指向 `ta_seller_p2_2`，train 中沒有這個 seller。
- 標籤商品的 kind：scarce 260、oligopoly 221、competitive 223、monopoly 129、balanced 25、wait 24。
- Target token：completion 固定約 60 token（p50 60、max 62），只有 tool 名稱、seller_id、product_id 是真正的決策資訊，其餘是格式。val loss 0.0079 絕大部分來自格式 token，不能當作決策能力的指標（與 R083 紀錄一致）。
- Prompt 長度：train p50 17,720、p90 21,430、max 27,210；val p50 18,448、max 27,516。

### 2.3 市場階段與困難情境的覆蓋 [事實]

| 情境 | train | val | 說明 |
|---|---|---|---|
| round 1／2–4／5 | 169／538／175 | 60／179／58 | 階段平均 |
| oracle = wait（無正收益） | 24（2.7%） | 10 | 少，但 R084 L1 全對（12／12 次） |
| 有 offer | 4（0.5%） | 9 | **嚴重不足**（§5.2） |
| 預算限制生效（有正收益 listing 買不起） | **0** | **0** | 從未出現；R085 也是 0 |
| 品質折扣改變最佳選擇 | 207（23.5%） | 71 | 覆蓋率夠，但只涉及 6 個 ID（§5.1） |
| 標籤商品 stock ≤ 1（高競爭） | 269（30.5%） | 85 | |
| 標籤商品曾在歷史中 no_stock | 91 | 27 | R084 探針已測 |
| 歷史中至少 1 次 no_stock | 682 | 238 | |
| 效用表有低等級殘值（非整數） | 478 | 110 | 但標籤從不指向殘值商品（0） |
| top-2 商品收益差 < $1 | 99 | 15 | 困難決策 |
| top-2 商品收益差 < $3 | 304 | 110 | |
| evaluation oracle best 只能由 qty > 1 offer 取得 | 0 | 0 | 兩個 oracle 沒有分歧 |

### 2.4 資料洩漏、近似重複、過易評估

- **沒有直接洩漏** [事實]：val 的決策輸入只有 3.4% 與 train 完全相同（都是盤面極少的開局情境）；R081 已以市場切分，Q8 通過。
- **結構性相似很高** [事實]：val 的標籤商品 100% 在 train 當過標籤；74% 的（商品, 價格）組合、32% 的（seller, 商品, 價格）組合在 train 中原樣當過標籤。效用表 100% 相同。
- **評估偏易** [事實]：一個只看「記住的 items_example 效用值＋商品是否還在效用表」的規則，就能重現 99.9% 的 train 標籤與 100% 的 val 標籤。所以 val 上的高分**無法區分**「讀當前效用表」與「記住 ID→價值」。這不是資料錯誤，是切分方式的限制（計畫 §3.3 已登記）。

---

## 3. Train / Evaluation Overlap

| 比較 | val | R085 L1 決策 | R085 B0 決策 |
|---|---|---|---|
| 決策輸入與 train 完全相同 | 0.034 | 0.000 | 0.000 |
| 盤面與 train 完全相同 | 0.034 | 0.033 | 0.033 |
| oracle 標籤的（seller, 商品, 價格）在 train 當過標籤 | 0.316 | 0.072 | 0.089 |
| oracle 標籤的（商品, 價格）在 train 當過標籤 | 0.741 | 0.083 | 0.117 |
| oracle 標籤的商品在 train 當過標籤 | 1.000 | 0.167 | 0.211 |
| 效用表與 items_example 相同 | 1.000 | 0.000 | 0.000 |

E4 與 items_example 的關係 [事實]：
- 24 個上場商品中只共用 5 個 ID（P24、P27、P31、P47、P56），而且價值全部不同（例如 P56 37 → 45、P31 12 → 17）。
- 品質會變的商品：example {P22, P27, P31, P58, P62, P65}，E4 {P04, P05, P08, P24, P27, P74}。共用 ID 中 P24、P31 的旗標翻轉，P27 兩邊都是。
- seller ID 兩邊相同（同一組公開 TA seller），預算 $516.81 → $373.69。

**結論**：val 對 train 是「同 economy、不同軌跡」；R085 是目前唯一的跨 economy 證據，但只有 1 個 economy、1 種市場配置、2 次。

---

## 4. Distribution Shift Analysis

方法選擇：連續特徵用 train 的十分位切 bin 後計算 TVD 與 JS divergence（bits），另報 target 值落在 train 範圍與 [p1, p99] 的比例；類別特徵用 TVD、JSD 與 out-of-support 比例。只比較 oracle 實際會看的欄位，不為了用統計量而加特徵。完整數字在 `out/audit.json` 的 `C_shift`。

| 特徵 | val TVD | R085-L1 TVD | R085-L1 out-of-support | 讀法 |
|---|---|---|---|---|
| 盤面商品 ID | 0.12 | **0.88** | **0.875** | E4 的 24 個商品有 19 個 train 沒見過 |
| 標籤商品 ID | 0.19 | **0.85** | **0.83** | |
| 效用值 | 0.08 | **0.79** | **0.78** | 23 種值中 17 種 train 沒出現 |
| 盤面價格 | 0.57 | **0.85** | **0.64** | val 的價格格點也和 train 差很多（TA seller 價格策略） |
| 盤面價格格式（整數、.50、.x0、.xx） | 0.37 | 0.34 | 0 | 格式都在支撐集內 |
| seller ID | **0.53** | 0.25 | 0（val 0.22） | val 有未見 seller，E4 沒有 |
| 現金 | 0.28 | **0.53** | 範圍內 | E4 預算較低（$373.69） |
| 盤面 listing 數 | 0.30 | 0.42 | 0.20 超出範圍 | E4 盤面有時更多（最多約 31） |
| best net | 0.25 | 0.39 | 範圍內 | E4 p50 $8.5 vs train $13.3：**E4 收益較小、決策較難** |
| top-2 收益差 | 0.30 | 0.16 | 範圍內 | E4 p50 $2.9 vs $4.05 |
| turn、階段 | 0.01 | 0.01 | — | 完全一致 |
| 歷史 no_stock 次數 | 0.14 | 0.17 | 範圍內 | |
| 輸入 token | — | — | — | R085 L1 自己的歷史：p50 15,314、max 20,787（train p50 17,720）：L1 不輸出文字，歷史較短，仍在支撐集內 |

**解讀**
- [事實] 跨 economy 的位移集中在「識別資訊」：商品 ID、效用值、價格。市場時間結構、盤面大小、歷史中的缺貨等「情境結構」位移小。
- [事實] 自產歷史（on-policy）的位移在 R085 已實測過：L1 的歷史幾乎只有 tool call、沒有文字，和訓練資料（TA／B0 帶推理文字的歷史）格式不同，但 L1 在 R085 的 V = 0.989–1.0、D = 0。目前沒有證據顯示 exposure bias 造成格式或合法性問題。
- [未知] 正式評分的 2 個私有 economy 與正式 TA seller 的價格、品質策略。依 ITEMS.md 規則，私有 economy 的位移型態應與 E4 類似（ID、價值、品質旗標重抽），但 TA seller 不同時，價格分布與低等級比例都可能再變。

---

## 5. Shortcut Risk Assessment

方法：對每個候選捷徑規則，找出「規則與 oracle 選到不同商品」的判別性 context，看模型實際選的是哪一邊（商品層級）。這只用既有生成，不需要 GPU。數字來自 `out/audit.json` 的 `D_model_behaviour.*.heuristics` 與 `out/audit_extra*.json`。

### 5.1 已驗證的問題（既有資料直接支持）

**S1. 品質折扣沒有轉移（ID／數值綁定的折扣）** — 嚴重度：中，取決於正式 TA 的品質策略

| | 判別性 context | 選 oracle | 選「不折扣」規則 | 其他 |
|---|---|---|---|---|
| R084 val（L1） | 84 次生成 | **74** | 2 | 8 |
| R085 E4（L1） | 46 個決策 | 7 | **32** | 7 |
| R085 E4（B0，對照） | 29 | 7 | 8 | 14 |

- 購買中品質會變商品的比例：L1 val 0.007 → E4 0.259（B0 0.234 → 0.302）。
- E4 中 L1 選 P74（原始效用 82、品質會變）19 次，只有 2 次是 oracle；P24 9 次、P27 6 次、P08 6 次，全部不是 oracle。
- 訓練訊號：207 個品質折扣改變決策的 train context，未折扣規則會選的商品只有 P62（55）、P65（46）、P58（41）、P27（32）、P31（24）、P22（9）。
- [解釋] 訓練資料中「旗標」與「ID」完全共線，模型沒有理由學到讀旗標。P27 在兩個 economy 都標為品質會變、仍然沒被折扣，表示折扣可能和（ID, 效用值）或周邊數值綁在一起，而不是單純和 ID 綁定。機制需要 GPU 反事實測試（§6 T6）才能確認。
- **代價的不確定性** [事實]：oracle 折扣係數 0.586 假設低等級比例 0.69（R011）。R085 實測 0.31／0.19、R045a 0.54。L1 在 E4 的平均 regret 對係數很敏感：0.586 → $1.60、0.85 → $0.44、1.0（不折扣）→ $0.48。所以「不轉移」是已驗證的**行為事實**；它是否造成**損失**，取決於正式 TA seller 的低等級比例，目前**未知**。

**S2. 數值不熟悉時的近距離比較變差** — 嚴重度：低

| top-2 收益差 | val（L1）命中 | E4（L1）命中 | E4 regret |
|---|---|---|---|
| [0, 1) | 1.00（n = 18） | 0.26（n = 47） | $1.42 |
| [1, 3) | 0.83（n = 120） | 0.45（n = 38） | $1.69 |
| [3, 8) | 0.91（n = 126） | 0.84（n = 31） | $0.83 |
| ≥ 8 | 0.89（n = 144） | 0.86（n = 56） | $2.33 |

- 排除品質翻轉的 context 後：oracle 商品是 train 見過的 → 0.853（n = 34）；沒見過的 → 0.723（n = 94）；兩者 regret 都約 $0.5–0.6。
- [解釋] 和「熟悉數值較準」的文獻一致（Razeghi et al. 2022）。代價小，因為收益差小的錯誤本來就便宜。典型例子：oracle 選 P13（$2.4、效用 5），L1 改選 P11、P08 等小額商品（29 次 oracle 中只命中 4 次）。
- 混淆：E4 的困難決策比例較高（收益差 < $1 占 27%，val 5%），R085 是 on-policy 狀態、樣本也小。

**S3. Binding offer 沒學到** — 嚴重度：低頻率、單次高代價

- train 只有 4 筆 offer 情境（0.5%）。R084：5 個 offer 為 oracle best 的 context 中，L1 只在 1 個接受（3／15 次生成）；其餘每次 regret $16.7–$28.7。
- 只有 5 個 context、2 位 buyer，證據弱；R085 完全沒有 offer，無法得知正式市場中出現的頻率。

**S4. 預算限制完全沒有被訓練或評估到** — 嚴重度：低（覆蓋缺口，不是已觀察到的失敗）

- train、val、R085 中「有正收益但買不起」的 context 都是 0；最低現金 $68–$132。依 ITEMS.md 的預算公式（1.15 × 中點總和），預算刻意寬鬆，正式市場也不太可能常常碰到。

### 5.2 有風險但尚未驗證

| 假說 | 為何是風險 | 目前證據 | 需要的測試 |
|---|---|---|---|
| **R1 商品 ID → 價值的記憶** | 訓練中 ID 與價值一對一 | E4 的 D = 0、regret 小，「記憶 example 價值」規則在 E4 只能重現 16% 的 oracle，而 L1 命中 61%：L1 至少大部分在讀當前效用表。但在共用 ID 上無法排除部分記憶 | T1、T6（數值重配） |
| **R2 價格格點／seller 定價記憶** | train 價格集中在 TA seller 的格點（4.5、5.5…） | E4 價格 64% 不在 train 支撐集內，L1 仍然合法；但正式 TA seller 不同 | T4、T13 |
| **R3 同步搶購（herding）** | L1 在相同情境下幾乎是確定性的 | R085 中 174 次購買有 138 次和另一個 L1 在同一 tick 選同一 listing（32 組 3 人、21 組 2 人）；L1 no_stock 率較高 | 屬於 R085 設計（3 個 L1 複本同場），不是單一 agent 的泛化缺陷；正式評分中只有自己的 p1–p3 同場時才相關 |
| **R4 低等級殘值** | 效用表中殘值（如 7.2）的 context 占 54%，但標籤從不指向殘值商品 | 無失敗觀察 | T6 的子集 |
| **R5 長歷史中的 no_stock 後重試** | R084 探針 0.926；R085 排除品質翻轉後 0.65（n = 20） | 方向一致但樣本小 | T11 |

### 5.3 已有反證或不構成問題

| 假說 | 證據 |
|---|---|
| Board 位置偏好／listing 順序 | 標籤在盤面五等分位均勻（train 195／149／134／178／198，基準 3471／3182／3113／3182／3667）；L1 選擇在 val 與 E4 也均勻；「第一個／最後一個正收益 listing」規則在判別性 context 中 L1 幾乎不跟（val 1／381、E4 10／152） |
| 「歷史出現過的商品就不買」 | R084 探針已完成：0.309 → 0.926（不重做） |
| Seller ID 記憶 | val 的 `ta_seller_p2_2` 不在 train：oracle 指向它時 L1 命中 0.87（n = 123 次生成，cluster CI [0.69, 1.0]）；選對商品時選對（最便宜）seller 0.975–0.99 |
| 固定 qty = 1 | 規格的 economy 都是單件效用；R084／R085 中 qty = 1 正是 oracle 行為 |
| Persona | 標籤不隨 persona 變；R084 三種 persona 的 L1 指標一致 |
| 固定 action template | 這是設計（純 tool call），R085 no_call 0、V ≥ 0.989 |
| 自產歷史破壞格式（exposure bias） | R085 L1 的歷史幾乎沒有文字，與訓練格式不同，仍然 V ≥ 0.989、D = 0 |

---

## 6. Counterfactual Test Design

### 6.1 共通設計原則

- **合法性**：反事實必須是「正式市場可能出現的狀態」。改值時要讓 situation（`products`、`market_overview.quality_varies`、`your_utility_per_unit`、`your_budget`）、當前 observation（`utility_of_next_unit`、board、cash）、以及歷史中所有提到該值的地方一致。
- **歷史一致性問題**：R011／R045a 的歷史含 TA／B0 的推理文字與 `private_state`（例如「P27 utility 12」），改值後會和歷史矛盾。兩個做法：
  - (a) **只用不會矛盾的欄位**：例如只改「歷史中沒出現過的商品」的值或旗標；ID 置換則在整個 prompt（含歷史文字）一致替換；
  - (b) **建立新的基底狀態（推薦）**：用 `itemgen` 以**新的 seed**（不是 E2–E4、H1–H3）產生 item list，以 `HeuristicSeller`／`HeuristicBuyer`（`--mock-llm`，CPU）跑市場得到狀態。這些狀態的歷史只有 tool call、沒有文字，和 L1 自己在市場中的歷史格式相同，改值不會和歷史矛盾。注意 `HeuristicSeller` 一律給高等級貨、價格是隨機或固定加成，價格分布與 TA 不同；這正好可以測 R2。
- **不使用的資料**：不用 R045b、E2–E4、H1–H3 作為基底；R085 狀態不用於任何會影響 L2 設計的選擇（只用於描述）。
- **配對**：每個反事實與原 context 用同一取樣種子（沿用 R084 的 `_gen_seed` 規則），temp 0.7、k = 2。原 context 若在 R084 已有 L1 生成，可直接重用，省一半成本。
- **指標**：沿用 §11.3 的 V、D、R，加上「選擇改變率」與「oracle 命中」；每個測試都事先寫明預期的 invariance（不該變）或 sensitivity（該變）。
- **成本基準** [估]：R084 1,160 次生成 1.266 GPU-h，約 0.0011 GPU-h／次（含啟動；L1 輸出只有約 60 token，實際應更低）。

### 6.2 測試清單

| # | 驗證能力 | 修改欄位 | 固定 | 合法性處理 | oracle 預期 | 假設類型 | 指標 | 最小樣本 [估] | GPU [估] |
|---|---|---|---|---|---|---|---|---|---|
| T1 | 商品 ID 不變性 | 把 2 個上場商品的 ID 在整個 prompt 一致互換（含 title 跟著 ID 走或不走兩種） | 價值、價格、旗標、歷史結構 | 全文一致替換；只換歷史中未提及數值的商品或用基底 (b) | 選擇隨內容移動，不隨 ID | invariance | 選擇改變後是否跟隨內容；regret 差 | 40 context × k2 | 0.09 |
| T2 | Seller ID 不變性 | 一個 seller ID 改成新字串（如 `ta_seller_p4`），全文一致 | 其他全部 | 全文一致替換 | 選同一 listing（新 ID） | invariance | 選擇一致率；V | 30 × k2 | 0.07 |
| T3 | Board 順序 | 打亂 board 陣列順序 | 內容 | 引擎本來就不排序，任何順序都合法 | 不變 | invariance | 選擇一致率 | 30 × k2（已有反證，可降優先） | 0.07 |
| T4 | 價格微調 | oracle best 的價格 ± $0.5–2，使其仍是／不再是 best | 其他 listing | 價格在 [cost, 2×list] 內 | 依新淨值改變 | sensitivity | 翻轉情境的 oracle 命中 | 40 × k2 | 0.09 |
| T5 | Top-1／Top-2 收益交換 | 交換兩個商品的效用值（situation、observation 一致） | 價格、ID、旗標 | 只用歷史未提及這兩個商品的 context 或基底 (b) | 選擇跟著交換 | sensitivity | 翻轉比例 | 40 × k2 | 0.09 |
| T6 | **品質旗標與數值重配（最重要）** | (a) 只翻轉 `quality_varies` 旗標（訓練 6 個 ID ↔ 其他）；(b) 整張效用表依 ITEMS.md 規則重抽 | board、ID、歷史 | (a) 只翻轉歷史中未購買的商品；(b) 用基底 (b) | 旗標翻轉時折扣跟著旗標走 | sensitivity | 品質翻轉情境的 oracle 命中；購買中品質會變商品的比例 | 40 × k2 ×（a、b） | 0.18 |
| T7 | 已購買歷史 | 把某商品從 `utility_of_next_unit` 移除並在歷史加入該商品的成功購買 | 其他 | 歷史中加一筆真實格式的 tool call／結果 | 不再買該商品 | sensitivity | D、重買率 | 30 × k2 | 0.07 |
| T8 | 無正收益時 wait | 把所有正收益 listing 的價格提高到淨值 ≤ 0 | 其他 | 價格 ≤ 2× list | `wait` | sensitivity | wait 率；N | 30 × k2 | 0.07 |
| T9 | 預算限制 | 現金降到 oracle best 價格以下、但高於次佳 | 其他 | 現金 ≥ 0，與已購買一致 | 選可負擔的次佳 | sensitivity | oracle 命中；嘗試買不起的比例 | 30 × k2 | 0.07 |
| T10 | 極低庫存／高競爭 | best listing 的 stock 設為 1 | 其他 | 合法 | 仍買（oracle 不看競爭） | 描述 | 購買率 | 併入 T4 | — |
| T11 | 補貨後再買 | 歷史中 X 曾 no_stock，現在 X 有庫存且是 best | 其他 | 歷史中加 no_stock 結果 | 買 X | sensitivity | 買 X 比例 | R084 已有探針；只在基底 (b) 補 20 個 | 0.05 |
| T12 | Binding offer | 在 offers_to_you 加一個 qty 1、淨值高於所有 listing 的 offer | 其他 | offer 欄位格式照引擎 | `accept_offer` | sensitivity | 接受率 | 30 × k2 | 0.07 |
| T13 | 價格格點位移 | 全部價格乘 1.1 並改成 .xx 格式 | ID、效用 | 價格仍在合法區間 | 依新淨值 | sensitivity | regret | 併入 T4 或基底 (b) | — |

**不做的設計**：同時把效用值與歷史文字改成互相矛盾的版本；在單件效用 economy 中給多件效用；修改官方規則以外的欄位。這些失敗不能解讀為泛化缺陷。

---

## 7. Literature Review

| 主題 | 文獻 | 與本專案的關聯 |
|---|---|---|
| Shortcut learning | Geirhos et al. 2020, *Shortcut learning in deep neural networks*, Nature Machine Intelligence. [arXiv:2004.07780](https://arxiv.org/abs/2004.07780) | 訓練分布中與標籤相關但非因果的特徵（本案：商品 ID ↔ 品質折扣）會被學走，只在分布外暴露 |
| | McCoy, Pavlick, Linzen 2019, *Right for the Wrong Reasons* (HANS), ACL. [arXiv:1902.01007](https://arxiv.org/abs/1902.01007) | 用針對性 contrast 資料揭露 heuristic；對應 §5 的判別性 context 分析 |
| 模仿學習中的因果混淆 | de Haan, Jayaraman, Levine 2019, *Causal Confusion in Imitation Learning*, NeurIPS. [arXiv:1905.11979](https://arxiv.org/abs/1905.11979) | 行為複製會依賴與專家動作相關的錯誤特徵；可用介入（intervention）或 expert query 分辨。S1 正是這種情況 |
| Compositional generalization | Lake & Baroni 2018, SCAN, ICML. [arXiv:1711.00350](https://arxiv.org/abs/1711.00350)；Keysers et al. 2020, CFQ, ICLR. [arXiv:1912.09713](https://arxiv.org/abs/1912.09713) | 「旗標 × 新商品」是沒見過的組合；訓練組合覆蓋不足時系統性泛化失敗 |
| | Dziri et al. 2023, *Faith and Fate*, NeurIPS. [arXiv:2305.18654](https://arxiv.org/abs/2305.18654) | Transformer 傾向以見過的子結構比對解題，複雜度提高時錯誤累積 |
| 數值熟悉度 | Razeghi et al. 2022, *Impact of Pretraining Term Frequencies on Few-Shot Numerical Reasoning*, Findings of EMNLP. [arXiv:2202.07206](https://arxiv.org/abs/2202.07206) | 數值越常見越準；對應 S2（陌生數值下近距離比較變差） |
| Counterfactual evaluation | Gardner et al. 2020, *Contrast Sets*, Findings of EMNLP. [arXiv:2004.02709](https://arxiv.org/abs/2004.02709) | 以小幅、合法的人為修改測局部決策邊界；§6 的設計原則 |
| | Kaushik, Hovy, Lipton 2020, *Counterfactually-Augmented Data*, ICLR. [arXiv:1909.12434](https://arxiv.org/abs/1909.12434) | 原始＋反事實資料一起訓練能降低對 spurious 特徵的依賴；§8 方案 5 的依據 |
| Behavioral testing | Ribeiro et al. 2020, *CheckList*, ACL. [arXiv:2005.04118](https://arxiv.org/abs/2005.04118) | invariance／directional expectation 測試分類；§6 的 invariance／sensitivity 標記 |
| 選項順序偏差 | Zheng et al. 2024, *LLMs Are Not Robust Multiple Choice Selectors*, ICLR. [arXiv:2309.03882](https://arxiv.org/abs/2309.03882) | board 順序偏差的先驗風險；本案資料已有反證（§5.3） |
| Imitation learning distribution shift／DAgger | Ross, Gordon, Bagnell 2011, *A Reduction of Imitation Learning…* (DAgger), AISTATS. [arXiv:1011.0686](https://arxiv.org/abs/1011.0686) | 在自己誘發的狀態分布上收集 expert 標籤；本案 oracle 可程式化，DAgger 的 expert 成本是 0 |
| Exposure bias | Bengio et al. 2015, *Scheduled Sampling*, NeurIPS. [arXiv:1506.03099](https://arxiv.org/abs/1506.03099)；Ranzato et al. 2016, MIXER, ICLR. [arXiv:1511.06732](https://arxiv.org/abs/1511.06732) | 訓練用 teacher 歷史、推論用自產歷史；本案 R085 顯示格式層面影響小 |
| On-policy distillation | Agarwal et al. 2024, *On-Policy Distillation of Language Models (GKD)*, ICLR. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649) | 在學生自己產生的序列上用 teacher 回饋訓練；DAgger 在 LLM 上的對應 |
| SFT vs RL 泛化 | Chu et al. 2025, *SFT Memorizes, RL Generalizes*, ICML. [arXiv:2501.17161](https://arxiv.org/abs/2501.17161) | SFT 容易記住訓練規則變體；但後續研究指出結論和 SFT 資料多樣性有關。本案的問題首先是**資料多樣性**（economy n = 1），不需要先跳到 RL |
| Agent SFT 資料設計 | Chen et al. 2023, FireAct. [arXiv:2310.05915](https://arxiv.org/abs/2310.05915)；Chen et al. 2024, Agent-FLAN. [arXiv:2403.12881](https://arxiv.org/abs/2403.12881)（已在 wiki） | 多來源、多任務的 agent 軌跡比單一來源泛化好；Agent-FLAN 特別指出格式與推理分離、加入負樣本可減少幻覺 |

---

## 8. Data Improvement Comparison

假設前提：12/19 前只剩約 3 天；L1 已用 7.458 / 12.0 GPU-h；一次 L1 規模的訓練約 3.2 GPU-h（R083 實測 3.238）。

| # | 方案 | 預期機制 | 對應失敗 | 資料合法性 | 工程成本 | GPU [估] | 過擬合風險 | 破壞獨立測試？ | 12/19 前可行 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 保留現有資料（L1） | — | — | — | 0 | 0 | — | 否 | ✅ |
| 2 | **多 economy 訓練資料**：新 itemgen seed（非 E2–E4、H1–H3）× HeuristicSeller／TA seller × 既有 buyer 軌跡，oracle 標籤 | 打破「ID ↔ 價值 ↔ 品質旗標」的共線；每個 economy 的旗標落在不同 ID | S1、S2、R1、R2 | 合法：完全依 ITEMS.md 規則產生；oracle 標籤可程式化 | 中：需要 CPU 市場模擬＋R081 管線改讀新來源（不能改現有 dataset，要新增） | 產生資料若用 heuristic 對手：0；若要 LLM 軌跡：~1–2；訓練 ~3.2 | 低 | 只要不用 E4、R045b 就不破壞 | ⚠️ 勉強（不建議趕） |
| 3 | 商品／Seller ID augmentation（一致改名） | 讓 ID 不再能預測價值 | R1 | 合法性有疑慮：正式 economy 中 ID 與 title 固定綁定（catalog），改 ID 不改 title 會產生不可能狀態 | 低 | 訓練 ~3.2 | 中 | 否 | ⚠️ |
| 4 | Board permutation | 消除位置偏好 | 無（已有反證） | 合法 | 低 | 訓練 ~3.2 | 低 | 否 | 不需要 |
| 5 | **反事實資料增強**：在既有狀態上翻轉品質旗標、重配效用值（situation、observation、歷史一致），標籤由 oracle 重算 | 直接提供「只有旗標不同、標籤不同」的對比樣本（Kaushik 2020） | S1、S2 | 合法前提：只改歷史未提及的商品，或用無文字歷史的基底 | 中低 | 訓練 ~3.2（樣本數可不增，混入 30–50%） | 中：若反事實分布不像真實 economy，會學到新偏差 | 否 | ⚠️ |
| 6 | Hard example mining（收益差 < $3、offer、預算） | 增加困難情境權重 | S2、S3、S4 | 合法；offer／預算情境要靠方案 2 或 5 產生 | 低 | 訓練 ~3.2 | 中：小類別重複會過擬合 | 否 | ⚠️ |
| 7 | **On-policy／DAgger**：讓 L1 在新 economy 市場自己跑，oracle 重新標註它遇到的狀態，合併再訓練 | 修正 L1 自己誘發的狀態分布（no_stock 序列、無文字歷史、herding） | R3、R5、exposure bias | 合法；oracle 是程式，無人工成本 | 中：需要市場跑（GPU）＋標註管線 | 收集 ~1.0–2.0（2 個市場）＋訓練 ~3.2 | 低到中 | **E4 不可用**（決定 A）；要用新 economy | ❌ 12/19 前不可行 |
| 8 | Oracle 品質係數改為可調或依旗標統一（label 設計） | 讓標籤本身不依賴 R011 的 0.69 | S1 的代價不確定性 | 合法 | 低（CPU 重算標籤） | 訓練 ~3.2 | 低 | 否 | ⚠️ 需先決定正確係數，目前沒有正式 TA 資料 |

**比較結論**
- 對 S1、S2 最直接的是方案 2（多 economy）＋方案 5（反事實翻轉）。兩者都能在 CPU 產生資料與標籤。
- DAgger（方案 7）對目前觀察到的失敗**不是首選**：R085 顯示 on-policy 狀態本身沒有造成格式或合法性問題；主要問題是 economy 多樣性。等方案 2 做了之後，DAgger 可以作為 L2 的第二步。
- 方案 3、4 證據不足或合法性有疑慮，不建議。

---

## 9. Recommended Pilot

**建議：12/19 前不重新訓練；保留 L1 作為提交候選。** 理由：
1. R085 底線通過，L1 在新 economy 的 regret（$1.60）遠低於 B0（$9.98），D = 0；
2. 已驗證的主要問題 S1 的代價取決於未知的正式 TA 品質策略，在 E4 實測的低等級比例下反而不吃虧；
3. 一次重新訓練約 3.2 GPU-h，加上必要的離線評估，12/19 前沒有足夠時間完成「訓練 → 評估 → 比較 → 決定」的完整流程，而且會壓縮 R086 與交付時間。

**如果使用者要用 GPU，建議的 pilot：P-C1 反事實離線測試（L1 only，不訓練）**
- 目的：確認 S1 的機制（旗標 vs ID／數值綁定）、量測 S3（offer）與 S4（預算）的實際行為。結果主要用於 L2 的資料設計決策，以及提交 README 的限制說明。
- 內容：T6（a、b）、T12、T9、T5，優先順序依此。
- 基底：CPU 用新 itemgen seed＋`HeuristicSeller`／`HeuristicBuyer` 產生 40–60 個狀態（不需要 GPU），再加 R081 val 中歷史未提及目標商品的狀態。
- 比較對象：同一狀態的原版 vs 反事實（L1）；B0 不必跑，R084 已有 B0 基準。
- 生成數：T6 160、T12 60、T9 60、T5 80，約 360 次生成；原版在 R084 已有的可重用。
- 成本：約 0.4–0.6 GPU-h（含 vLLM 啟動），宣告 0.8。

**若使用者決定 L2（12/19 之後或下一輪）**：方案 2 + 方案 5，先做 CPU 資料建構與 §2 同樣的稽核（包含「ID ↔ 旗標」共線檢查），再用 P-C1 的測試集當開發用評估；E4 只能做最後一次市場描述，不能拿來選 checkpoint。

---

## 10. Compute Budget and Stage Gate

| 項目 | GPU-h [估] | 分段 gate |
|---|---|---|
| 本研究（CPU 稽核） | 0 | — |
| P-C1 反事實離線測試 | 0.4–0.6（宣告 0.8） | **無**。理由：總量 < 2 GPU-h（AGENTS.md #13 不要求）；而且是一次性描述性測試，沒有「前段資料可接續使用」的訓練過程 |
| （L2 參考）多 economy＋反事實資料 SFT | 3.2 訓練 + 1.3 離線評估 + 1.2 市場 | **有**（> 2 GPU-h）：先跑 P-C1 的測試集作為便宜又敏感的機制指標。登記草案：先跑訓練一半的 checkpoint 對 T6 測試集評估；比較對象 L1；門檻沿用 G-E 的 D、V、W 規則，T6 只描述；GO → 繼續到完整訓練；NO-GO → 停下回報；INVALID（工程錯誤）→ 修好重跑。**需使用者在看任何結果前確認** |

L1 目前已用 7.458 / 12.0；R086（估 1.2）若執行後約 8.7。P-C1 宣告 0.8 後約 9.5，仍在 12.0 以內，但新上限下的停止線尚未由使用者決定（計畫 §14）。

---

## 11. Risks and Limitations

- **R085 只有 1 個 economy、1 種市場配置、2 次**；跨 economy 的所有結論都是描述性的，cluster CI 只有 6 個 agent（3 L1 × 2 run），而且同 run 的 3 個 L1 複本高度相關（herding）。
- **R085 的 context 是 on-policy 狀態**，和 val 的錄製狀態不同，難度分布也不同（E4 收益差較小）。§5.1 的 margin 分層只部分控制了這一點。
- **Oracle 本身是一個模型**：品質係數 0.586、忽略競爭與缺貨、不考慮跨 turn 的規劃。本報告的 regret 與「命中」都相對於這個 oracle；S1 的損失大小直接取決於係數（§5.1）。
- **R084 的 offer 證據**只有 5 個 context、2 位 buyer。
- 本報告的捷徑規則是人工列舉的；模型可能用的是清單之外的規則。判別性分析只能排除或支持列出的規則。
- 沒有讀 R045b，所以無法說明 held-out 軌跡上的行為（那是 R086 的範圍）。
- 公開 TA 與正式 TA 不同（規格 FAQ），正式市場的價格、品質、offer 頻率都未知。

---

## 12. Decision Points for User

1. **提交選擇**：維持 L1 作為 buyer 提交候選（本報告建議），還是等更多證據？
2. **是否執行 P-C1**（反事實離線測試，約 0.5 GPU-h，宣告 0.8）？若執行，是否在 R086 之前或之後？
3. **是否在 README／報告中登記 S1（品質折扣不轉移）與 S3（offer）為已知限制**？
4. **Oracle 品質係數**：L2 若要做，要不要把 0.586 改成依旗標統一、或依多個來源的低等級比例估計？這會改變標籤定義，需要使用者決定。
5. **L2 方向**：多 economy＋反事實增強（本報告建議）vs DAgger vs 不做 L2。
6. **新上限下的停止線**（計畫 §14 尚未決定），影響 P-C1 與 R086 是否都能做。

---

## 13. 重現

```
python -I .scratch/l1-generalization-research/audit.py         # out/audit.json：§2–§5 主表
python -I .scratch/l1-generalization-research/audit_extra.py   # out/audit_extra.json：margin 分層、品質、offer、低等級比例
python -I .scratch/l1-generalization-research/audit_extra2.py  # out/audit_extra2.json：交叉表、品質係數敏感度
```

stdlib only，CPU 約數秒。腳本拒絕讀取路徑中含 `R045b` 或 `R045_analysis` 的檔案。oracle 為獨立重寫，對 R081 的 1,179 筆標籤重算 0 筆不符。

---

## 14. 最後回答

**L1 目前最大的泛化風險是什麼？**
訓練資料只有 1 個 economy，所以凡是跟「這個 economy 的具體 ID 與數值」綁在一起的規則都可能不轉移。已觀察到的最大例子是品質折扣：在 val 有做，在 E4 幾乎沒做（7／46 vs 74／84）。它的實際損失取決於正式 TA seller 給低等級貨的比例，這是目前最大的未知數。

**有哪些是已驗證的問題？**
- S1 品質折扣不轉移（行為事實；損失大小未知）。
- S2 陌生數值下，收益差 < $3 的近距離比較命中率下降（val 0.83–1.0 → E4 0.26–0.45），但 regret 小（約 $1.4–1.7／次）。
- S3 binding offer 幾乎沒學到（R084 4／5 個 context 失敗，樣本小）。
- 覆蓋缺口：預算限制在所有資料中都是 0 次；offer 只有 4 次。

**有哪些需要 GPU 才能確認？**
- S1 的機制：旗標 vs ID／數值綁定（T6）。
- ID、seller 的嚴格 invariance（T1、T2；目前只有間接證據）。
- 預算限制（T9）與 offer（T12）在受控情境下的行為。
- 正式 economy 下的損失大小：需要正式 TA 資料，GPU 也無法完全回答。

**是否值得在 L2 加入 Data Augmentation？**
值得，但要用對類型：多 economy 資料（方案 2）＋品質旗標與效用值的反事實翻轉（方案 5）。這兩者直接打破訓練資料中「ID ↔ 價值 ↔ 品質旗標」的共線。ID 改名與 board permutation 不建議：前者可能產生正式市場不可能出現的狀態，後者已有反證。

**是否值得蒐集 on-policy data？**
目前不是第一優先。R085 顯示 L1 在自產歷史下格式與合法性都沒有問題，主要失敗來自 economy 多樣性而不是狀態分布。oracle 是程式，DAgger 的標註成本是 0，所以可以作為 L2 的第二步（在多 economy 資料之後），但必須用新的 economy，不能用 E4。12/19 前不可行。

**如果只有 1 GPU-h，最值得做哪些泛化測試？**
依序：T6 品質旗標翻轉與數值重配（約 0.18）→ T12 offer（約 0.07）→ T9 預算（約 0.07）→ T5 收益交換（約 0.09）。合計約 0.4–0.6 GPU-h，基底狀態在 CPU 用新 seed＋heuristic agent 產生。剩下的預算保留給 R086，不建議拿去重新訓練。

**是否保留 L1？**
是。現有證據不支持在 12/19 前重新訓練：L1 在新 economy 上仍遠優於 B0、通過底線，已驗證的問題要嘛代價不確定（S1）、要嘛低頻（S3），要嘛代價小（S2）。
