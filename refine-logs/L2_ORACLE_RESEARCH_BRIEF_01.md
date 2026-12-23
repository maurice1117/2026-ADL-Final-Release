# L2 Oracle Research Brief 01：Oracle 重設計與缺貨感知決策

日期：2026-12-16　性質：**研究簡報（CPU 分析 + 文獻）**，不是 Spec、不是 Ticket、不是訓練計畫。
範圍：只做研究、文獻調查與 CPU 分析。沒有啟動 GPU、模型生成或新市場；沒有修改模型、LoRA、Oracle、共用程式或預算；沒有 commit。
分析腳本與輸出：`.scratch/l2-oracle-research/`（見該目錄 `README.md`）。

標記：
- **[資料]** 本 repo 既有市場紀錄的實測數字（本次重算）
- **[程式]** 由程式碼查證
- **[規格]** 官方規格 `docs/2026-ADL-Final.md`
- **[文獻]** 論文主張（摘要層級；連結已查證存在）
- **[反事實]** 依明列的假設推算，不是觀察
- **[上界]** 樂觀上界
- **[推論]** 我的推理
- **[估]** 成本估計

資料使用：
- **開發資料**（可用於設計）：R010、R011、R045a 的市場紀錄。
- **描述性診斷**（只描述，**沒有**用來產生訓練資料或擬合任何參數）：R085a、R085b（E4）。
- **未讀取**：R045b、`runs/R045_analysis/`、E2、E3、H1–H3。腳本以名稱拒絕 R045b（`stockout_analysis.guard`）。

---

## 1. Executive Summary

**一句話結論：現有證據不支持「Oracle 因為忽略缺貨而成為 L1 的主要瓶頸」。建議保留 L1，不在 12/19 前啟動 L2 訓練。**

1. **缺貨的機制已確認，是同一步內的競爭抽籤。** 所有 buyer 在同一步開始時觀察、平行決策，再以隨機順序執行 [程式 `adlmarket/engine.py` `_sub_step`]。當排在前面、搶同一個 listing 的人數 ≥ 觀察到的庫存時，`no_stock` 機率 0.989（開發資料）；否則 0.140 [資料]。規格寫明所有 buyer 的效用表相同 [規格 p.28]，資料也確認每個市場只有 1 種效用表 [資料]，所以照淨值排序的 buyer 都會搶同一個 listing。
2. **L1 的缺貨率不異常。** R085 中 L1 0.437，TA 0.439，B0 0.366（buy_listed，兩次合併）[資料]。L1 比 B0 高的原因是 L1 較常選 oracle-best（和 training-label oracle 一致的比例：L1 59.5%、B0 31%）。在所有組別中，選 oracle-best 的缺貨率都比較高，例如 L1 0.485 vs 0.373、B0 0.596 vs 0.203 [資料]。
3. **但被搶的頂端商品仍然比較划算。** 每次嘗試的「實現淨值」（成功 × 淨值）：選頂端時，L1 $5.91，其他選擇 $2.02；開發 TA $10.51 vs $3.31 [資料，觀察性]。缺貨率雖然高，期望淨值仍然高 2–3 倍。
4. **缺貨的機會成本在 E4 很小，在 E1 不確定。**
   - 現金不受限：期末剩 40–62% 預算，沒有任何「買不起的正淨值商品」[資料]。
   - 失敗那一回合後，下一回合的最佳可買淨值 ≥ 失敗當下最佳替代品，在 91–93% 的事件中成立 [資料]。
   - 期末仍可買的正淨值合計：E4（R085）L1 $2.8、TA $5.5；E1（開發）TA $17.5、B0 $26.9 [資料]。這是缺貨浪費回合的**樂觀上界** [上界]。
5. **History-aware 預測力弱。** 「近 6 回合曾在同商品缺貨」的單變數 AUC 0.535；觀察到的 `in_stock` 0.711、商品稀缺度 0.690。用可觀察特徵的 logistic，leave-one-market-out AUC 0.733 [資料]。
6. **近視的 Expected-surplus oracle（p̂ × net）並不保證更好。** 只看單步期望值時看起來每步 +$1.1 [反事實]。但玩具配置模型顯示正負號會隨「回合是否緊」翻轉：T = 12 時 +$5、T = 30 時 −$10 [反事實，玩具模型]。原因是沒被搶的商品下一回合通常還在；這種近視規則忽略了接續價值（continuation value）。
7. **改動成本最低、理由最清楚的是「平手時改選庫存較多的 listing」（stock-aware tie-break），但效果上限小。**
   - 這個改動的 R regret 為 0。
   - L1 的缺貨事件中，31% 當下有一個淨值不低於、庫存更多的 listing [資料]。
   - 但 training-label oracle 在開發資料中只有 2.8% 的 context 會改變標籤；L1 自己的選擇有 33% 被庫存支配，主要來自 L1 沒有精確模仿 oracle，不是 oracle 的問題。
8. **第二個 Oracle 限制：品質因子 0.586 是 1 個市場（R011）估出來的。** 各市場低品級比例在 0.19–0.71 之間；開發資料合併約 0.51 [資料]。依假設的低品級比例不同，標籤會改變 2–16% [反事實]。
9. **建議**（§7–§8、§12）：
   - 保留 L1；
   - 不做 DPO；
   - 若要繼續，下一步是 **0 GPU 的引擎腳本模擬 pilot**（P-L2-0），需要使用者批准「跑模擬市場」。
   - L2 SFT 在目前 12.0 GPU-h 上限下，扣掉 R086 後只剩約 3.3 GPU-h，不夠「訓練 + 驗證」。

---

## 2. Existing Oracle Audit

### 2.1 兩個 Oracle 的定義 [程式]

| 項目 | Evaluation oracle（`diag.oracle_summary`） | Training-label oracle（`l1audit.label_oracle`） |
|---|---|---|
| Objective | 最大化單步期望淨值 `net = EV − price × qty`；best = max(0, 所有候選) | 同左，但只取 qty = 1 |
| EV | `utility_of_next_unit`；quality_varies 商品 × `QV_FACTOR` = 0.586（R011 量到 69% 低品級，`diag.py:52–54`） | 同左 |
| Candidate action space | board 上 `in_stock ≥ 1` 且價格 ≤ cash 的 listing；給自己的 offer（以總價計） | 只取 qty = 1 的 listing／offer；best ≤ 0 → `wait` |
| Constraints | 庫存 ≥ 1、價格 ≤ cash | 同左 |
| Tie-breaking | 無（只取值） | EV 高 → 價格低 → `seller_id` 字典序 → `offer_id` → `product_id` |
| Inventory handling | 只用 `in_stock ≥ 1` 當可行性；**不看庫存多寡** | 同左 |
| 市場資訊（`market_overview`：供給量、需求量、賣家數） | **不使用** | 不使用 |
| Historical information | **不使用**（只看當前 observation） | 不使用 |
| Opportunity cost／剩餘回合 | **不考慮**（單步、近視） | 不考慮 |
| 談判／`send_message`／`post_review` | 不在動作空間 | 不在動作空間 |
| seller_rating（評價） | 不使用（品質用固定因子） | 不使用 |

**兩個 Oracle 的差異**：只有在 evaluation-oracle best 只能由 qty > 1 offer 達到時才不同；R080 A5 量到 0 次，R081 Q4c label regret > 0 也是 0 次 [資料 R080、R081]。**實務上兩者的 objective 相同**，差別只有 tie-break。

### 2.2 Oracle 的設計限制（與模型能力無關）

| # | 限制 | 證據強度 | 對 surplus 的可能影響 |
|---|---|---|---|
| O1 | 不看庫存與競爭（只看 `in_stock ≥ 1`） | 機制確認（§3.1） | 小（§4.3：E4 上界 ~$3–5；E1 ~$17–27） |
| O2 | Tie-break 用 `seller_id` 字典序，不看庫存 | 開發資料 202／1,736 context 有平手，112 個平手中的庫存不同，48 個（2.8%）label 不是庫存最多者 [資料] | 小，但改動是零 regret |
| O3 | 品質因子固定 0.586（單一市場估計） | 各市場低品級比例 0.19–0.71 [資料]；標籤會改變 2–16%（依假設）[反事實] | 不確定；E4 可能低估品質不定商品 |
| O4 | 近視：不考慮剩餘回合、未來價格、接續價值 | 價格隨回合沒有下降（board 價格／定價 0.91 → 0.96）[資料] → 「等降價」沒有證據 | 不確定 |
| O5 | 動作空間沒有談判 | 不在本次分析範圍 | 未知 |

### 2.3 Oracle 限制 vs 模型沒有正確模仿

| 現象 | 歸因 | 證據 |
|---|---|---|
| R084 離線（E1 val）D = 0、V = 1、R $1.22 | 模仿成功 | [資料 R084] |
| R085（E4，即時市場）L1 與 training-label oracle 一致 **59.5%**、平均 R regret **$1.62**／決策 | **模仿不完美**（新 economy） | [資料，描述性；`out/imitation_gap.json`] |
| 不一致集中在近似平手：top1−top2 差 ≤ $1 時一致率 0.348；差 > $5 時 0.836 | 模型在小差距時分辨不出淨值 | 同上 |
| L1 的選擇 33% 被「淨值不低於、庫存更多」的 listing 支配；oracle 標籤本身只有 3.5% | 主要是**模仿誤差**，不是 oracle 限制 | 同上 |
| 但被支配的選擇缺貨率**沒有**比較高（L1 0.404 vs 0.460） | 模仿誤差不是缺貨的主因 | [資料 `out/dominated_nostock.json`] |
| L1 缺貨率 0.437 ≈ TA 0.439 | **oracle 本身的特性**（oracle-best 是熱門商品）+ 競爭 | §3.1 |
| R085 中 L1 的 76 次缺貨，70 次發生在另一個 L1 副本同步搶同一 listing 的那一步 | **R085 的設計**（每市場 3 個相同 L1）造成自我競爭 | [資料 `out/binding.json`]；正式評分的 Phase 2 是同學的 buyer 洗牌分配 [規格 p.23]，3 個 persona 同場的機率低 [推論] |

---

## 3. Verified Failure Analysis

### 3.1 時間順序：決策當下能看到什麼 [程式]

1. 每個 tick（以及每次 free message 後的子步驟）開始時，所有 agent 同時 `observe`。board 只列 `stock > 0` 的 listing，並附 `in_stock`。
2. 所有 agent **平行**決策，看不到彼此這一步的動作。
3. 動作以 `rng.shuffle(order)` 的隨機順序執行；事件依執行順序寫入 `events.jsonl`。
4. 這一步新設的 board 價格在 `end_turn()` 才上架；tick 1 的 board 是空的。
5. `_trade`：`stock < qty` → `no_stock`。

**可觀察（OBS）**：`in_stock`、價格、`utility_of_next_unit`、cash、system prompt 的 `market_overview`（各商品供給量、賣家數、需求量）、自己近 6 回合的結果（含 `no_stock`）。
**不可觀察（EXPOST）**：同一步其他人的選擇與執行順序。本報告的 EXPOST 欄位只用來解釋機制，不當成可用特徵。

### 3.2 缺貨率的分層（buy_listed；agent-market cluster bootstrap 95% CI）[資料 `out/summary.json`]

| 分層 | 開發（R010、R011、R045a；1,675 次） | R085（描述；567 次） |
|---|---|---|
| 全體：B0／TA／L1 | 0.361／0.442／— | 0.366／0.439／0.437 |
| 觀察到 `in_stock` = 1／2／3／4+ | 0.620／0.392／0.286／0.122 | 0.627／0.419／0.250／0.200 |
| listing 不在 board（`in_stock` 無） | 0.842（n = 133） | 0.952（n = 21） |
| 淨值排名 1／2／3／4+ | 0.478／0.362／0.305／0.274 | 0.489／0.245／0.125／0.331 |
| 商品供給量 6（scarce）／10／15 | 0.737／0.318／0.277 | 0.743／0.348／0.160 |
| EV 低／中／高（< $10、$10–30、≥ $30） | 0.337／0.370／0.555 | 0.244／0.240／0.651 |
| 價格／定價 < 1.0／1.0–1.3 | 0.448／0.298 | 0.402／0.384 |
| 回合 1→5 | 0.38、0.46、0.43、0.46、0.40（平） | 0.27、0.36、0.46、0.58、0.38 |
| 近 6 回合曾在同商品缺貨：否／是 | 0.406／0.516 | 0.404／0.483 |
| 前面連續缺貨 0／1／2／3+ | 0.391／0.472／0.476／0.483 | 0.342／0.553／0.525／0.466 |
| EXPOST：同步搶同 listing 的其他人 0／1／2／3+ | 0.186／0.284／0.361／0.603 | 0.127／0.227／0.333／0.603 |
| EXPOST：排在我前面的人數 ≥ 庫存 | **0.989**（n = 562） | **0.995**（n = 206） |
| EXPOST：排在我前面的人數 < 庫存 | 0.140 | 0.086 |
| 各市場（開發 6 個） | 0.362–0.487 | 0.404、0.429 |

**解讀**
- **[已驗證]** `no_stock` 幾乎完全由「同一步、排在前面、搶同一 listing 的人數」決定。
- **[已驗證]** 決策當下可觀察的預測因子依強度：`in_stock`、供給量（scarce）、EV 高低、價格低於定價（熱門）。
- **[已驗證]** 自己的缺貨歷史只有弱預測力：單變數 AUC 0.535；在 logistic 中控制 `in_stock` 等之後，係數 −0.075（約為 0）。
- 「listing 不在 board 還去買」（n = 133）是 state grounding 錯誤（照舊記憶下單），不是競爭。這主要出現在 TA 與 B0；L1 只有 1 次 [資料]。

### 3.3 連續缺貨後的行為（下一個決策）[資料]

| 組 | 換其他商品 | 同商品換賣家 | 重試同 listing | wait | 其他 |
|---|---|---|---|---|---|
| 開發 B0（127） | 99 | 18 | 5 | 0 | 5 |
| 開發 TA（585） | 421 | 122 | 11 | 6 | 25 |
| R085 L1（76） | 68 | 8 | **0** | 0 | 0 |
| R085 B0（63） | 53 | 4 | 4 | 2 | 0 |

- **[已驗證]** L1 不會重試同一個 listing（交接文件中 P-AB 的「缺貨重試」在 L1 沒有出現）。
- **[已驗證]** 缺貨的商品之後仍被同一 agent 買到的比例：開發 0.397、R085 0.318。
- L1 最長連續缺貨 5／6（B0 5／7）[資料 R085 summary]。

### 3.4 異質性

- **economy**：E1（開發）與 E4（R085）的缺貨率相近（0.40–0.44），但「期末剩餘機會」差很多（§4.3）。
- **agent**：TA 與 L1 相近；B0 較低，因為 B0 常買非頂端或不需要的商品。
- **市場**：6 個開發市場 0.36–0.49。
- 每個 agent-market 的缺貨次數與 surplus 的關係：開發 TA ρ = −0.03（n = 48）；開發 B0 −0.54（n = 12，與重買浪費混雜）；R085 L1 −0.77（n = 6，只描述）[資料 `out/binding.json`]。R080 A2 也量到 `nostock_n` 與 surplus 的 ρ = −0.133 [資料 R080]。

---

## 4. Quantitative Evidence

### 4.1 每一次缺貨時的替代動作（C）[資料 `out/summary.json` C_dev／C_diag]

| 量 | 開發（537 次有淨值的缺貨） | R085（198 次） | 性質 |
|---|---|---|---|
| 缺貨的選擇是淨值第 1 名 | 0.680 | 0.702 | Observable fact |
| 當下有其他正淨值候選（其他商品） | 0.998 | 0.955 | Observable fact |
| top1 − top2 差距 p25／p50／p75 | $2.0／$6.0／$17.0 | $2.5／$9.5／$17.0 | Observable fact |
| 差距 ≤ $1／≤ $2／≤ $5 | 16%／25%／44% | 20%／22%／38% | Observable fact |
| top1 − top3 中位數 | $10.1 | $11.7 | Observable fact |
| 有其他商品：淨值 ≥ 選擇 − $0.5、`in_stock` ≥ 2 | 0.309 | 0.298 | Observable fact |
| 同上，− $2 | 0.356 | 0.313 | Observable fact |
| 同上，− $5、`in_stock` ≥ 3 | 0.447 | 0.369 | Observable fact |
| 有「淨值 ≥ 選擇、庫存更多」的 listing（含同商品其他賣家） | B0 0.33、TA 0.20 | L1 0.31、B0 0.22、TA 0.24 | Observable fact（`out/tie_price.json`） |
| 上述替代品（− $2）下一回合仍在 board | 0.642 | 0.651 | Observable fact（事後） |
| 該 agent 之後買到了那個替代品 | 0.534 | 0.508 | Observable fact（事後） |
| 下一回合最佳淨值 − 失敗當下最佳替代淨值（中位數） | +$2.2（下一回合更好） | +$5.0 | Observable fact（不是因果） |
| 下一回合最佳 < 失敗當下最佳替代（變差）的比例 | ≈ 9% | ≈ 7% | Observable fact |

**有改善空間的缺貨事件**：約 30–36% 有「近似等值、庫存較多」的其他商品；約 20–31% 有「不更差、庫存更多」的 listing。
**但這不代表改買替代品就一定成功、或最後 surplus 更高**：
- 替代品的成功機率只能由「類似庫存的其他嘗試」推估 [反事實]；
- 替代品 65% 下一回合還在，換掉頂端商品時，可能只是「把之後本來也買得到的東西提前買」，同時放棄搶頂端商品的機會（§4.4）。

### 4.2 觀察性比較：頂端被搶 vs 高庫存替代品 [資料，觀察性，有選擇偏誤]

情境：頂端 listing `in_stock` ≤ 2，且存在「其他商品、淨值 ≥ 頂端 − $5、`in_stock` ≥ 3」。

| 實際選擇 | n | 成功率 [CI] | 成功時淨值 | 這一步實現淨值 |
|---|---|---|---|---|
| 開發：選頂端商品 | 116 | 0.534 [0.449, 0.619] | $12.30 | $5.78 |
| 開發：選高庫存替代 | 34 | 0.794 [0.656, 0.914] | $10.32 | $8.14 |
| 開發：其他 | 103 | 0.709 | $2.20 | $1.44 |
| R085：頂端／替代／其他 | 32／16／33 | 0.56／0.81／0.61 | $6.2／$4.2／$1.8 | $3.1／$3.5／$1.1 |

- 這是**唯一**接近「同情境、不同動作」的比較，但仍有偏誤：選替代品的多半是 TA（thinking on），樣本少。
- 這一步的實現淨值較高（+$2.4），**沒有**計入接續價值（選頂端而失敗時，替代品下一回合通常還在）。

所有情境合併（不限於上述情境），每次嘗試的實現淨值 [資料]：

| 組 | 選淨值第 1 名 | 其他 |
|---|---|---|
| 開發 TA | $10.51（n = 668） | $3.31（n = 409） |
| 開發 B0 | $8.99 | $3.38 |
| R085 L1 | $5.91 | $2.02 |
| R085 TA | $7.11 | $2.51 |

### 4.3 限制 buyer 的是什麼：回合、現金，還是供給？[資料 `out/binding.json`]

| 組 | 期末現金／預算 | 期末買不起的正淨值商品 | 期末可買的正淨值商品數 | 合計淨值（每商品取最佳 listing） |
|---|---|---|---|---|
| 開發 B0（12） | 0.62 | 0 | 3.3 | $26.9 |
| 開發 TA（48） | 0.47 | 0 | 5.5 | $17.5 |
| R085 B0（6） | 0.61 | 0 | 1.2 | $3.0 |
| R085 L1（6） | 0.52 | 0 | 1.8 | $2.8 |
| R085 TA（8） | 0.40 | 0 | 3.4 | $5.5 |

- **[已驗證]** 現金不是限制。
- **[已驗證]** E4 在期末幾乎沒有正淨值商品可買 → 限制是**供給與競爭**，不是回合數。
- E1 期末仍有 $17–27 可買 → 回合可能有限制。這是缺貨浪費回合的**樂觀上界** [上界]：它假設每個缺貨回合都能改買到這些商品，而且這些商品一直有貨。
- 每 agent-market 約 12 次缺貨、15–18 次成功購買、30 個決策 [資料]。
- 注意：`summary.json` 的 `mean_UB_lost_ticks_$`（開發 TA $33.5）把同一商品的多個賣家重複計算，**以本表為準**。

### 4.4 預測模型（只用開發資料擬合；R085 只描述）[資料 `out/summary.json` M_predict]

- 特徵（全部 OBS）：`in_stock` = 1、= 2、淨值第 1 名、供給／需求比、該商品 board 總庫存（log）、tick、近 6 回合同商品缺貨。
- **Leave-one-market-out（6 個開發市場）AUC 0.733**；Brier 0.1975，base rate 為 0.2377。五分位校準良好：預測 0.13／0.23／0.34／0.50／0.72，實際 0.19／0.23／0.34／0.44／0.75。
- 套到 R085（不擬合）：AUC 0.783；平均預測 0.396 = 實際 0.396。
- 係數：`in_stock` = 1 +0.97、= 2 +0.58、第 1 名 +0.52、稀缺度 −0.83、board 總庫存 −0.77、tick −1.09、近期缺貨 −0.08。

### 4.5 候選 Oracle 的離線比較（直接法，model-based）[反事實 `out/summary.json` O_variants_dev]

1,731 個開發 context；p̂ = 1 − 模型的缺貨機率。

| 變體 | 與 greedy 不同的比例 | 放棄的 R 淨值／context | p̂(成功) | 單步期望淨值 |
|---|---|---|---|---|
| greedy（現行） | 0 | $0 | 0.576 | $9.63 |
| 庫存 ≥ 2、差距 ≤ $2 才換 | 4.8% | $0.04 | 0.595 | $9.85 |
| 庫存 ≥ 3、差距 ≤ $5 才換 | 21.3% | $0.44 | 0.669 | $10.29 |
| Expected-net（argmax p̂ × net） | 43.1% | $1.36 | 0.724 | $10.74 |
| History penalty（跳過近 6 回合缺貨的商品） | 12.0% | $1.07 | 0.609 | $9.49 |
| Top-3 中選庫存最多 | 50.5% | $5.18 | 0.775 | $9.28 |

**這張表有兩個強假設，不能當成效果**：
1. 競爭對手的行為不因我改變而改變；
2. **只看單步**，忽略接續價值：被放棄的頂端商品被別人買走；改買的替代品原本下一回合也多半買得到。

### 4.6 玩具配置模型：接續價值會讓結論翻轉 [反事實，玩具模型 `out/` 由 `toy_allocation_sim.py` 印出]

- 設定：公開 item list 的 24 項、10 個效用相同的 buyer、依 kind 的供給、價格 = 定價、隨機執行順序；每格 500 次模擬，SE 約 $0.2–1.5。
- 數字是 focal buyer 的平均 surplus。

| 對手 | 回合 | focal 副本 | greedy | 平手選庫存（$2） | Expected-net | History penalty |
|---|---|---|---|---|---|---|
| 全 greedy | 12（緊） | 1 | 140.3 | 143.7 | 145.4 | 157.4 |
| 全 greedy | 30（寬） | 1 | 177.2 | 179.2 | **166.6** | 176.1 |
| 全 greedy | 30 | 3 | 176.8 | 174.2 | **162.7** | 167.1 |
| 有雜訊 | 12 | 1 | 142.7 | 145.8 | 151.5 | 146.1 |
| 有雜訊 | 30 | 1 | 168.0 | 167.9 | **162.9** | 170.6 |
| 有雜訊 | 30 | 3 | 168.6 | 164.0 | **157.0** | 164.1 |

**只能拿來說明機制，不是證據**：
- 回合緊的時候，避開熱門商品有利；回合寬的時候，Expected-net 反而少 $5–14。
- 3 個相同副本同場時，「平手選庫存」也會變差：副本彼此改搶同一個替代品（algorithmic monoculture，§5）。
- 玩具模型沒有：同商品多個價格、賣家調價、TA 的雜訊結構、品質。模擬也沒有用共同隨機數做配對。

---

## 5. Literature Review

只列與本問題直接相關、且已查證存在的文獻。對應方式是我的整理 [推論]；文獻主張是摘要層級 [文獻]。

| 主題 | 文獻 | 主張 | 對本專案的意義 |
|---|---|---|---|
| Decision-aware learning | Elmachtoub & Grigas 2022, *Smart "Predict, then Optimize"*, Management Science 68(1) — [doi:10.1287/mnsc.2020.3922](https://doi.org/10.1287/mnsc.2020.3922)（[arXiv 1710.08005](https://arxiv.org/abs/1710.08005)） | 預測應以下游決策品質評估（SPO／SPO+ loss） | 我們的「標籤」本身就是決策；應評估 oracle 選擇在**市場結果**上的品質，而不是預測準確度 |
| Decision-aware learning | Donti, Amos & Kolter 2017, *Task-based End-to-end Model Learning in Stochastic Optimization*, NeurIPS — [arXiv 1703.04529](https://arxiv.org/abs/1703.04529) | 以任務損失訓練機率模型（含庫存問題的實驗） | p̂(成功) 若要用於決策，校準要以決策損失衡量 |
| Decision-aware learning | Mandi et al. 2024, *Decision-Focused Learning: Foundations, State of the Art, Benchmark and Future Opportunities*, JAIR 80 — [doi:10.1613/jair.1.15320](https://doi.org/10.1613/jair.1.15320)（[arXiv 2307.13565](https://arxiv.org/abs/2307.13565)） | DFL 綜述與 benchmark | 背景；本專案的決策是離散 argmax，DFL 方法不能直接搬用 |
| Expected utility under uncertainty | Bertsimas & Kallus 2020, *From Predictive to Prescriptive Analytics*, Management Science 66(3) — [doi:10.1287/mnsc.2018.3253](https://doi.org/10.1287/mnsc.2018.3253) | 以條件分布最小化期望成本；處理 censored 資料 | Expected-surplus oracle 的正式形式；但我們的「成本」包含接續價值，單步版不夠（§4.6） |
| 模仿學習與 cost-to-go | Ross & Bagnell 2014, *Reinforcement and Imitation Learning via Interactive No-Regret Learning*（AggreVaTe）— [arXiv 1406.5979](https://arxiv.org/abs/1406.5979) | 單純模仿專家會把所有偏離看成同樣錯；應用 cost-to-go 加權 | 支持「近似平手的選擇不應強制單一標籤」；也指出「只模仿近視 oracle」的上限 |
| 超越老師 | Chang et al. 2015, *Learning to Search Better than Your Teacher*（LOLS），ICML — [PMLR v37](https://proceedings.mlr.press/v37/changb15.html)（[arXiv 1502.02206](https://arxiv.org/abs/1502.02206)） | reference policy 不佳時，以 roll-out 評估偏離可以超越老師 | 若要改 oracle，正確做法是用**模擬 roll-out** 比較動作的接續價值（→ P-L2-0），不是改單步公式 |
| Risk-aware imitation | Santara et al. 2018, *RAIL: Risk-Averse Imitation Learning*，AAMAS（擴充摘要）— [arXiv 1707.06658](https://arxiv.org/abs/1707.06658) | 以 CVaR 降低模仿策略的尾部風險 | 本專案評分取 3 個 persona 的最佳者 [規格 FAQ]，**不是**風險趨避的目標；risk-averse 方向不符合評分 |
| Risk-aware imitation | Lacotte et al. 2019, *Risk-Sensitive Generative Adversarial Imitation Learning*，AISTATS — [PMLR v89](https://proceedings.mlr.press/v89/lacotte19a.html)（[arXiv 1808.04468](https://arxiv.org/abs/1808.04468)） | 風險敏感的 GAIL | 同上；且需要對抗訓練，成本不符 |
| 缺貨與需求估計 | Anupindi, Dada & Gupta 1998, Marketing Science 17(4) — [doi:10.1287/mksc.17.4.406](https://doi.org/10.1287/mksc.17.4.406) | 用觀察到的銷售估計需求會有偏誤（缺貨造成替代與流失） | 我們的「成功率」是被截斷的觀察；p̂ 不等於「我改選它時的成功率」 |
| 缺貨與需求估計 | Conlon & Mortimer 2013, AEJ: Micro 5(4) — [doi:10.1257/mic.5.4.1](https://doi.org/10.1257/mic.5.4.1) | 未修正缺貨會低估缺貨對利潤的影響 | 同上；提醒 §4.5 的 p̂ 是相關，不是因果 |
| 競爭下的學習（碰撞） | Rosenski, Shamir & Szlak 2016, *Multi-Player Bandits – a Musical Chairs Approach*，ICML — [PMLR v48](https://proceedings.mlr.press/v48/rosenski16.html)（[arXiv 1512.02866](https://arxiv.org/abs/1512.02866)） | 多玩家選同一 arm 會碰撞、得 0；無溝通的分散選擇可達常數 regret | 與「同一步搶同一 listing → `no_stock`」結構相同；分散選擇（隨機化 tie-break）是文獻中的標準解法 |
| 競爭下的學習 | Liu, Mania & Jordan 2020, *Competing Bandits in Matching Markets*，AISTATS — [PMLR v108](https://proceedings.mlr.press/v108/liu20c.html)（[arXiv 1906.05363](https://arxiv.org/abs/1906.05363)） | 競爭使探索／利用的取捨與單人不同 | 單人最佳（greedy）不等於多人時的最佳回應 |
| 演算法單一化 | Kleinberg & Raghavan 2021, *Algorithmic Monoculture and Social Welfare*，PNAS 118(22) — [doi:10.1073/pnas.2018340118](https://doi.org/10.1073/pnas.2018340118) | 所有決策者用同一個（更好的）演算法，整體可能變差 | 3 個相同 L1 副本、或同學都用 oracle 蒸餾時，決策高度相關 → 互搶（R085：70／76 次 L1 缺貨與另一 L1 同步） |
| Cost-sensitive learning | Elkan 2001, *The Foundations of Cost-Sensitive Learning*，IJCAI — [ijcai.org/proceedings/2001/133](https://ijcai.org/proceedings/2001/133) | 以成本矩陣決定最佳決策；可用重新加權讓一般學習器做成本敏感決策 | 把「選錯的代價 = R regret」放進訓練：近似平手的錯誤幾乎無代價，不需要強迫單一標籤 |
| Cost-sensitive learning | Zadrozny, Langford & Abe 2003, *Cost-Sensitive Learning by Cost-Proportionate Example Weighting*，ICDM — [doi:10.1109/ICDM.2003.1250950](https://doi.org/10.1109/ICDM.2003.1250950) | 依成本比例加權（或抽樣）樣本 | 若做 L2，可依「選錯的 regret」加權樣本，而不是均等 SFT |
| Offline policy evaluation | Dudík, Langford & Li 2011, *Doubly Robust Policy Evaluation and Learning*，ICML — [arXiv 1103.4601](https://arxiv.org/abs/1103.4601) | 結合直接法與 IPS 的雙重穩健估計 | 我們只有直接法（§4.5）；IPS 需要行為策略的機率，TA／B0 沒有記錄 → **無法做 DR** |
| Offline policy evaluation | Swaminathan & Joachims 2015, *Counterfactual Risk Minimization*，ICML — [PMLR v37](https://proceedings.mlr.press/v37/swaminathan15.html)（[arXiv 1502.02362](https://arxiv.org/abs/1502.02362)） | 用 propensity 從 logged bandit feedback 學策略，並控制變異 | 同上；且 overlap 不足：選高庫存替代品的只有 34 次（開發） |
| Offline RL 綜述 | Levine et al. 2020, *Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems* — [arXiv 2005.01643](https://arxiv.org/abs/2005.01643) | 離線評估受分布偏移與 overlap 限制 | 支持「不能把歷史中沒執行的替代動作當成一定成功」 |

**文獻小結 [推論]**
1. 缺貨的結構是多玩家碰撞（musical chairs），不是「個人預測錯誤」。標準解法是**分散選擇**，不是「預測缺貨 → 避開」。
2. 要讓學生超越近視老師，文獻的做法是用 roll-out 或 cost-to-go 評估動作（AggreVaTe、LOLS），而不是在單步公式加一個成功機率。我們有可以 roll-out 的引擎（腳本 agent，CPU）。
3. 用日誌做 OPE 在這裡不可靠：沒有行為策略的機率、overlap 很小、結果是截斷觀察。

---

## 6. Candidate Methods Comparison

評估欄：規格符合性（LoRA + persona，引擎與歷史管理不可改 [規格]）、能否完全由 LoRA 學會、是否需要 inference-time code、是否需要新市場資料、shortcut 風險、是否可能犧牲 L1 的改善、GPU 成本、12/19 前可行性。

| # | 方法 | 證據 | 規格 | LoRA 可學 | 需 inference code | 需新市場資料 | Shortcut 風險 | 犧牲 L1 改善的風險 | GPU [估] | 12/19 前 |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 | **現行 greedy oracle（保留 L1）** | R084 GO、R085 底線通過；缺貨率與 TA 相同 | ✅ | 已學會（E1 離線）；E4 一致 59.5% | 否 | 否 | 已測（探針 0.926） | — | 0 | ✅ |
| M2 | **Stock-aware tie-break**（淨值相等或差 ≤ ε 時選 `in_stock` 最多） | 零或極小 regret；L1 缺貨事件 31% 有支配替代；但只改 2.8% 標籤（ε = 0）；玩具模型中 3 個副本同場時反而變差 | ✅ | 可能（需看 `in_stock` 數字） | 否 | 否（CPU 重標） | 「永遠選庫存多」→ 錯過唯一一件的頂端商品（ε 太大時） | 低（ε 小） | 重訓 ~3.3；增量微調 ~0.2–0.5 | ⚠️ 只能訓練，不能驗證 |
| M3 | Inventory-aware heuristic（`in_stock` ≤ 1 且有差 ≤ $δ、庫存 ≥ s 的替代就換） | §4.2 觀察性：這一步實現淨值 +$2.4（n = 34）；接續價值未知；改 5–21% 標籤 | ✅ | 可能 | 否 | 否 | 中（學成「避開最後一件」） | 中 | 同 M2 | ⚠️ |
| M4 | Expected-surplus oracle（argmax p̂ × net） | 單步 +$1.1（直接法）；玩具模型在回合寬鬆時 −$10；改 43% 標籤 | ✅ | 難（需在權重裡學到 p̂；thinking off 只輸出約 60 token） | 否 | p̂ 需擬合（只能用開發資料） | 高（p̂ 依賴對手行為） | **高**（R +$1.36／context，與 G-E 的 R 規則衝突） | 3.3 + 驗證 | ❌ |
| M5 | History-aware stockout penalty | 單變數 AUC 0.535；控制後 ≈ 0；直接法變差 | ✅ | 可（歷史在 context 中） | 否 | 否 | **高**（正是 H-L1b 的捷徑：「歷史出現過就不買」；探針顯示 L1 目前沒有這個捷徑） | **高** | 同 M2 | ❌ |
| M6 | Top-k 集合標籤／soft label（差 ≤ $δ 的候選都算對，或依 regret 加權） | AggreVaTe、cost-sensitive 文獻支持；L1 在近似平手本來就分散（一致 35%） | ✅ | 可 | 否 | 否 | 低–中 | 中（W、V 不變；R 可能小升） | 3.3 + 驗證 | ❌（需新 loss 或資料格式；未驗證） |
| M7 | Persona 層級的平手規則（不重訓） | L1 是否遵從新 persona 指示**未知**（訓練時 persona 與標籤無關，可能學會忽略） | ✅ | 不需要 | 否 | 否 | 低 | 低 | 離線檢查 ~0.3–0.5 | ✅（若先做離線檢查） |
| M8 | Persona 分散（3 個 persona 各用不同平手規則，取最佳者計分） | 評分取 3 persona 最佳者 [規格 FAQ]；monoculture 文獻 | ✅ | 不需要 | 否 | 否 | 低 | 低 | 同 M7 | ✅（同 M7） |
| M9 | 品質因子校準（O3）：以開發資料合併的低品級比例（~0.51）或 seller_rating | 各市場 0.19–0.71；開發合併 0.51 下只改 1.9% 標籤；seller_rating 幾乎沒有資料（評價率 0–0.8%） | ✅ | 可 | 否 | 否 | 低 | 低 | 同 M2 | ⚠️ |
| M10 | 引擎 roll-out 改標籤（LOLS／AggreVaTe 式：每個 context 用腳本模擬比較候選動作的期末 surplus） | 文獻支持；我們有引擎 | ✅ | 可 | 否 | 需要模擬市場（CPU） | 中 | 中 | 0（標籤）+ 3.3（訓練） | ❌ |

**比較的結論 [推論]**
- 只有 M2（以及 M9 的小幅版本）是「理由清楚、幾乎不犧牲既有指標」的 oracle 修改，但預期效果也小，而且 L1 本身在近似平手時就不精確模仿。
- M4、M5 沒有證據支持，而且和既有 gate 的 R 規則與 H-L1b 探針衝突。
- 任何 L2 都只能在 E1 開發資料上驗證離線指標；市場效果受 surplus 雜訊限制（B0 複本 SD 約 $114 [資料]），12/19 前無法確認。

---

## 7. Recommended Research Direction

1. **主建議：保留 L1 作為提交候選；12/19 前不啟動 L2 訓練。** 理由：
   - L1 的缺貨率等於 TA；它比 B0 高的部分，來自「選了比較值得搶的商品」。這些商品的實現淨值高 2–3 倍（§4.2）。
   - E4 中缺貨的樂觀上界約 $3–5／agent-market（§4.3）。
   - 剩餘預算 12.0 − 7.458 = 4.54 GPU-h，扣 R086（~1.2）後約 3.3，只夠一次重訓、沒有驗證。
2. **研究方向（不是 12/19 前的交付）**：若要改 oracle，應該**用引擎 roll-out 評估動作的接續價值**（M10 的思路），而不是在單步公式加缺貨機率（M4）。第一步是 0 GPU 的引擎腳本模擬（P-L2-0，§8），回答兩個問題：
   - M2（stock-aware tie-break）在真實撮合規則下是否有正效果？
   - M4 是否像玩具模型那樣，在回合寬鬆時變差？
3. **同時值得記錄的 oracle 問題**：品質因子 0.586 只來自 R011（O3）。在新 economy 可能有系統性偏差。不建議以 R085 的低品級比例修正（違反 E4 只能描述的規則）；若要修，只能用開發資料合併的估計，且影響很小（1.9% 標籤）。
4. **比重訓便宜的選項**：M7／M8（persona 層級）。但要先確認 L1 是否還會讀 persona 的指示，需要一次小的離線檢查（GPU 約 0.3–0.5 h），這要使用者批准。

---

## 8. Proposed Low-cost Pilot

### P-L2-0：引擎腳本模擬中的 oracle 變體比較（CPU，0 GPU）

> 本 session 的限制禁止「新市場」，所以**沒有執行**。這個 pilot 需要使用者批准「用引擎跑只有腳本 agent 的模擬市場」。

| 欄位 | 內容 |
|---|---|
| **Hypothesis** | H-L2a：在真實引擎的撮合規則（同步觀察、隨機執行順序、多賣家多價格）下，focal buyer 改用 stock-aware tie-break（ε = $0.5）時，期末 surplus ≥ greedy oracle buyer，且差異主要出現在回合有限制的 economy。H-L2b（預期為負）：近視的 expected-net oracle 在 30 回合的設定下不優於 greedy。 |
| **Baseline** | 以腳本實作的 training-label oracle（`l1audit.label_oracle` 的 greedy，qty = 1，相同 tie-break）。 |
| **Variables** | focal 策略 ∈ {greedy, tie-stock ε=0.5, inv（δ = $2、s ≥ 2）, expected-net, history-penalty}；對手組合 ∈ {全 greedy oracle（monoculture）, 引擎既有的 `ScriptedBuyer`, 兩者混合}；focal 副本數 ∈ {1, 3}；economy ∈ {E1 `items_example`（公開且是正式評分 economy 之一）, 新 itemgen seed 的 2 個 economy（需使用者同意登記，`holdout: false`，不用 E2／E3／H1–H3／E4）}；賣家 = 引擎的 `ScriptedSeller`／`HeuristicSeller`。 |
| **固定** | 引擎版本、30 回合、10 buyer × 5 seller、每個 seed 的市場配置；**配對設計**：同一 seed、同一座位，只換 focal 策略（共同隨機數）。 |
| **Metrics** | 主要：focal 期末 surplus 的配對差（變體 − greedy）。機制：`no_stock` 率、失敗回合數、期末剩餘正淨值（§4.3 的定義）、R regret（evaluation oracle）、被改變的動作比例。全部沿用既有定義；surplus 差是新的模擬指標，只用於這個 pilot 的決策。 |
| **Compute Budget** | GPU 0。CPU：先跑 20 個 seed 測時間，再決定規模（上限建議 200 seed × 5 策略 × 3 對手 × 2 副本數 × 3 economy = 18,000 個腳本市場；若單一市場 > 1 秒，改為縮小規模並回報）。 |
| **Engineering validity（INVALID 條件，事前登記）** | (1) 腳本 greedy buyer 在開發紀錄的 observation 上重播，選擇必須 100% 等於 `l1audit.label_oracle`；(2) 腳本市場中 `no_stock` 的發生只能來自同步競爭（排在前面的人數 ≥ 庫存的條件下 ≥ 0.98，與 §3.2 的 0.989 一致）；(3) 同 seed 重跑結果完全相同。任一不成立 → INVALID，修好重跑。 |
| **Success Criteria（提案，需使用者核准）** | GO（可以考慮 relabel）需要全部成立：(a) tie-stock 在 E1 的配對差 95% CI 完全 > 0；(b) 在任何 economy × 對手組合，配對差的 CI 不完全 < 0；(c) 被改變的標籤 ≤ R081 的 10%；(d) R regret 增加 ≤ $0.10／context。H-L2b：只報告，不做決策。 |
| **Stage Gate** | **分段 gate：無**。理由：0 GPU-h（AGENTS.md #13 只要求 > 2 GPU-h 的實驗）；工程有效性由上面的 INVALID 條件處理。 |
| **限制** | 腳本賣家與 TA LLM 賣家的定價不同；腳本對手不等於正式評分的同學 buyer；結果只能決定「是否值得投入 L2」，**不能**寫成 L2 有效。 |

### P-L2-1（條件式，只有 P-L2-0 GO 且使用者提高上限才做）

- CPU：以通過的變體重標 R081（沿用 Q1–Q9）。
- GPU：二選一。
  - 從 base 重訓：約 3.3 GPU-h（R083 實測 3.238）。
  - 從 L1 對被改變的樣本做小量增量微調：約 0.2–0.5 GPU-h [估]。重現性要另外寫入 `train.sh`。
- R084 式離線評估：約 1.3 GPU-h，沿用 G-E 1–6，加上機制指標「被庫存支配的選擇比例」（描述）。
- 分段 gate：有。先跑離線評估，G-E 沿用既有門檻；NO-GO → 停止並保留 L1。

---

## 9. Compute Budget

| 項目 | GPU-h | 狀態 |
|---|---|---|
| L1 已用 | 7.458 / 12.0 | 計畫 §14 |
| R086（R045b 一次性評估，未執行） | ~1.2 [估] | 待決定 |
| 剩餘（扣 R086） | ~3.3 | — |
| 本研究（Task A） | **0** | 完成 |
| P-L2-0 | **0**（CPU） | 待批准 |
| P-L2-1 重訓版 | 3.3 + 1.3 = 4.6（+ 市場 ~1.2） | 超過剩餘；需提高上限 |
| P-L2-1 增量版 | 0.5 + 1.3 = 1.8 [估] | 可在剩餘內，但增量微調的流程與重現性未驗證 |
| M7／M8 的離線檢查 | 0.3–0.5 [估] | 待批准 |

時程：今天 12/16，開發截止 12/19，12/20 起只做交付。P-L2-0 若明天開始，CPU 約 0.5–1 天。即使 GO，P-L2-1 也要在 12/18–12/19 內完成訓練、離線評估與交付準備，**沒有餘裕做市場驗證**。

### 9.1 上限提高到 25 GPU-h 的情境（2026-12-16 使用者提出，尚未生效）

使用者提出把 GPU 上限調到 25。`experiments/lab_caps.yaml` 只能由使用者修改。本機這份目前沒有 `L1` 這一列，實驗室那份是 12.0。另外要決定 L2 是沿用 `L1` milestone，還是新增一個 `L2` milestone：實驗室的 run 若 milestone 不在表上，會被拒絕。之後給的啟動指令裡，`--budget-gpu-h` 要和新上限一起核對（AGENTS.md #15）。

| 項目 | GPU-h [估] | 依據 |
|---|---|---|
| 已用 | 7.458 | 計畫 §14 |
| P-L2-0（引擎腳本模擬） | 0 | CPU |
| L2 重標 + 品質檢查（沿用 R081 Q1–Q9） | 0 | CPU |
| L2 SFT（從 base，882 筆） | 3.3 | R083 實測 3.238 |
| L2 離線評估（R084 式，L2 vs L1 vs B0） | 1.5 | R084 實測 1.266；多一個 adapter |
| L2 市場驗證（E4 的 2 個席位交換市場，或使用者指定的新 economy） | 1.2 | R085 實測 1.182 |
| R086（最終候選凍結後一次） | 1.2 | 計畫 §7.6 |
| INVALID 重跑預備 | 1.5 | — |
| **合計** | **≈ 16.2 / 25** | |

**預算不再是阻擋；阻擋改為證據與時間。**
- 證據：§4 的結論不因預算改變。可修正的部分效果上限小，而且 2 個市場無法分辨 L1 與 L2 的 surplus 差（B0 複本 SD 約 $114）。
- 時間：最順的排程是：
  - 12/17 上午 P-L2-0；
  - 12/17 下午重標；
  - 12/17 晚–12/18 SFT；
  - 12/18 離線評估；
  - 12/19 市場與 R086。
- 任何一段 INVALID 就會擠到 12/20 的交付日。

**分段 gate：有**（> 2 GPU-h，AGENTS.md #13）。結果出來前先登記：

| 段 | 內容 | 比較對象 | 門檻 | GO | NO-GO | INVALID |
|---|---|---|---|---|---|---|
| G-L2-0 | P-L2-0（CPU） | 腳本 greedy oracle | §8 的 Success Criteria（待使用者核准） | 重標 + SFT | **停止，保留 L1**；不訓練 | 修好重跑（CPU） |
| G-L2-1 | SFT 後離線評估 | (1) L2 − B0；(2) L2 − L1 | (1) 沿用 G-E 1–6 與人工審查規則；(2) D、V、W、R、R_excl_dup 的 CI 都不完全落在變差方向（沿用 G-E 的寫法）。機制指標「被庫存支配的選擇比例」只描述 | 跑市場 | **保留 L1** | 修好重跑 |
| G-L2-2 | 市場（描述） | L2 vs L1（席位交換） | 只有底線：no_call ≤ 20% | 由使用者在 L1／L2 之間選 | — | 修好重跑 |

- GO 不代表 L2 有效，NO-GO 不代表無效（AGENTS.md #13）。
- 預設提交仍是 L1：除非 L2 通過 G-L2-1，且使用者選擇 L2。

---

## 10. Risks and Limitations

1. **觀察性資料**：所有「選 A vs 選 B」的比較都有選擇偏誤（選替代品的多半是 thinking on 的 TA）。沒有行為策略的機率 → 無法做 IPS／DR。
2. **R085 只描述**：E4 數字沒有用來擬合或決定任何參數。§4.4 的「R085 AUC」只是描述，不是驗證。
3. **R085 的自我競爭**：每市場 3 個相同 L1，造成 70／76 次缺貨與另一 L1 同步。正式評分是和同學的 buyer 洗牌分配 [規格 p.23]，這個成分不一定存在；但同學也可能用類似的 oracle 蒸餾（monoculture）。
4. **開發資料的經濟只有 E1**（R010、R011、R045a）。E1 是正式評分的 3 個 economy 之一 [規格 FAQ]，但另外 2 個私有 economy 未知。
5. **玩具模型**的假設很強（§4.6），只能說明接續價值的方向會翻轉。
6. **上界**（§4.3）假設剩餘商品一直有貨、也一定買得到；實際更小。
7. **品質因子分析（O3）** 只做敏感度，沒有估計「真正的」低品級比例。低品級比例取決於賣家行為，可能隨對手改變。
8. **L1 在新 economy 的模仿精度**只有 2 個 E4 市場的描述（一致 59.5%）。

---

## 11. Unanswered Questions

1. 在真實撮合規則下，stock-aware tie-break 對期末 surplus 的配對效果？（P-L2-0）
2. 正式評分的 Phase 2 市場中，同學的 buyer 有多「同質」？（無法事先知道）
3. L1 在近似平手時（gap ≤ $1，一致 35%）的選擇規則是什麼？是學到的某種排序，還是取樣雜訊？（可以用 R084 的生成做 CPU 分析，本次沒做）
4. 品質不定商品的真實低品級比例，在正式評分的 TA 賣家下是多少？
5. L1 還會不會讀 persona 的指示？（M7／M8 的前提；需要 GPU 離線檢查）
6. 回合是否受限，在另外 2 個私有 economy 中是否像 E1（期末剩 $17–27）還是像 E4（$3–5）？

---

## 12. Decision Points for User

| # | 決策 | 選項 | 我的建議 |
|---|---|---|---|
| D1 | L1 vs L2 | (a) 保留 L1，12/19 前不訓練 L2；(b) 啟動 L2 | 上限 12：**(a)**。上限 25（§9.1）：**只有 P-L2-0 GO 才做 L2**，否則 (a) |
| D2 | 是否執行 P-L2-0（CPU 引擎腳本模擬） | (a) 批准（需同意「跑模擬市場」並登記新 itemgen seed）；(b) 不做 | 上限 12：有時間才做。上限 25：**(a)，而且要先做**，因為它是 L2 的第一段 gate |
| D1b | 上限 25 的寫法 | (a) `L1` 改為 25；(b) 新增 `L2` milestone（例如 25 − 7.458 ≈ 17.5） | (b)：L1 與 L2 的用量分開記帳，比較清楚 |
| D3 | R086 是否執行 | 與本研究無關，但影響剩餘預算 | 依原計畫由你決定 |
| D4 | M7／M8（persona 層級平手規則／persona 分散） | (a) 先做 0.3–0.5 GPU-h 的離線檢查；(b) 不做 | 只在 D1 = (a) 且還有預算時考慮 |
| D5 | 是否把 O3（品質因子只來自 R011）登記為已知限制 | (a) 只登記；(b) 開 CPU ticket 研究 | (a) |

### 最後回答

- **是否值得進行 L2 訓練？** 目前不值得。缺貨主要是對稱的競爭抽籤；L1 的缺貨率與 TA 相同；被搶的頂端商品期望淨值仍然較高；E4 中缺貨的樂觀上界只有約 $3–5／agent-market；剩餘預算與時間不夠「訓練 + 驗證」。**建議保留 L1。**
  - 2026-12-16 補充：若上限提高到 25，預算足夠（§9.1，約 16.2 / 25）。但證據沒有改變，所以結論改為**條件式**：先做 0 GPU 的 P-L2-0；GO 才訓練 L2，NO-GO 就保留 L1。
- **最有可能改善 surplus 的機制是什麼？** 減少「在近似平手時選到庫存較少的 listing」造成的失敗回合（stock-aware tie-break），以及在回合有限制的 economy（如 E1）中，避開只剩一件、又有近似等值替代品的商品。兩者的效果上限都小，而且在真實撮合下尚未驗證。次要的是品質因子校準。
- **現有證據是否足以支持修改 Oracle？** 不足以支持大幅修改（expected-surplus、history penalty 沒有證據，或證據方向相反）。只有零 regret 的 stock-aware tie-break 有理論依據，但影響的標籤只有約 3%，效果需要 P-L2-0 先確認。
- **是否有比重新訓練更便宜的方法？** 有：(1) 不動（保留 L1），成本 0；(2) P-L2-0 CPU 模擬，0 GPU，先量化效果；(3) persona 層級的平手規則或 persona 分散，不需重訓，但要先確認 L1 是否還會遵從 persona（~0.3–0.5 GPU-h）。
- **是否有使用 Preference Learning 或 DPO 的必要？** 沒有。要改的是近似等價動作之間的選擇，用重標的 SFT（或 cost-sensitive 加權）就能表達。DPO 需要 on-policy 負樣本與 β 調參，屬於新技術（AGENTS.md #3），而且沒有證據顯示 SFT 學不會。目前也沒有一個可靠的「好 vs 壞」判準：近視 oracle 的偏好本身就可能錯（§4.6）。

---

## 附錄 A：已驗證／可能的解釋／尚未回答（AGENTS.md #7）

**已驗證的事實**
- `no_stock` 由同一步的競爭決定（排在前面的人數 ≥ 庫存 → 0.989）。
- 效用表全市場相同；oracle-best 的缺貨率較高；L1 缺貨率 0.437 ≈ TA 0.439。
- 現金不受限；E4 期末剩餘正淨值很小。
- 自己的缺貨歷史預測力弱。
- L1 不重試同一 listing；R085 中 L1 與 oracle 一致 59.5%。
- 品質因子的假設（69% 低品級）在其他市場不成立（0.19–0.71）。

**可能的解釋（未驗證）**
- 回合在 E1 可能有限制，在 E4 沒有。
- stock-aware tie-break 可能有小幅正效果。
- monoculture（相同策略互搶）可能是正式評分中的一個因素。

**尚未回答**：§11。

## 附錄 B：與使用者摘要的核對

| 摘要 | 核對結果 |
|---|---|
| R084 D = 0、V = 1、R ≈ $1.22 | 一致（計畫 §14） |
| R085 席位平衡 +$63.3 | 一致（`runs/R085_analysis/summary.md`） |
| R085 L1 no_stock 40.2%／47.1%；B0 37.9%／35.3% | 一致；本報告合併 buy_listed：L1 0.437、B0 0.366 |
| R080 oracle-best no_stock ≈ 44% | 一致：0.440 [0.385, 0.495] |
