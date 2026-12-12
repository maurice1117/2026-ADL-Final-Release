# Seller Research Brief 02：Robustness & Persona Portfolio

日期：2026-12-13。前一份：[SELLER_RESEARCH_BRIEF_01.md](SELLER_RESEARCH_BRIEF_01.md)。

**性質**
- 只做 CPU 研究與策略設計。
- 沒有 GPU、新市場、模型推論、訓練。
- 沒有修改 persona、adapter、規則、共用程式或 LoRA L1。
- 下文的 persona 草案只寫在本文件裡，**沒有寫入任何正式 persona 檔案**。

**標記**

| 標記 | 意義 |
|---|---|
| [事實] | 本專案資料實測，或官方資料統計 |
| [程式] | 由程式碼查證 |
| [規格] | 官方規格或 FAQ |
| [文獻] | 外部文獻（只讀摘要） |
| [假說] | 尚未驗證的研究假說 |
| [估計] | 成本或收益估計 |
| [未知] | 尚未回答 |

**可重現性**
- 官方資料稽核程式：[`seller_brief_02/hf_seller.py`](seller_brief_02/hf_seller.py)
  - 讀取 `miulab/ADL26W-final-train` 在 revision `fa0f94c` 的版本。
  - parquet 的 sha256 與 `training/download.sh` 釘選的值相同：`85e4824b…a815`。
- 本專案市場的數字沿用 Brief 01 的 [`seller_an.py`](seller_brief_01/seller_an.py)。
- 讀取範圍沒有包含 R045b、`R045_analysis`、`tmp/r045_smoke`、E2、E3、E4、H1–H3。

---

## 1. Executive Summary

1. **評分核對** [程式＋規格]：Brief 01 的 local grade 1.307，算法和官方程式一致，但它的意義和正式評分不同。
   - 1.307 是三個 B0 複本各自 grade 的**平均**，三個值分別是 1.304、1.125、1.491。
   - 每個複本只有 1 個 agent-market，沒有 rotation，對手是已釋出的 TA。
   - 正式評分的計算方式：
     - 每個 persona agent 在每個 economy 取 raw 平均，在該 economy 用 TA 錨點換成 grade，再對 3 個 economy 平均。
     - 學生分數取三個 persona 中 grade 最高的那一個。
     - 每個 phase 封頂到 [0, 權重]。
   - **grade 如何換算成分數，官方沒有寫**；這部分交給 grade estimation 主線。
2. **官方資料的定價分布和本專案明顯不同** [事實]：
   - 官方 seller 軌跡中，成交單位有 15.3% 高於 1.02 × list，6.2% 高於 1.2 × list。
   - 依市場結構分：
     - 只有一個 seller 的商品：24.4% 高於 list
     - 供給短缺的商品：18.0%
     - 供給過剩的商品：10.3%
   - 本專案 949 筆成交中，這個比例是 **0%**。
   - 官方資料還有很一致的**末期降價**模式：
     - 依市場進度分 4 段，`set_price` 中屬於降價的比例依序是 9% → 42% → 64% → 80%。
     - `set_price` 價格／list 的中位數依序是 1.00 → 0.93 → 0.90 → 0.85。
3. **但分布落差很大，不能直接遷移** [事實]：
   - 市場大小：官方主要是 3×3 或 6×6；本專案是 5×10。
   - 商品數：官方 12 種；本專案 24 種。
   - 回合數：官方隨機，2–16 回合；本專案固定 5 回合。
   - buyer 價值：官方每種商品 3 件且遞減；本專案只有第 1 件有價值。
   - 價值／list：官方中位數 1.38；E1 中位數 1.60。
   - 預算：官方約 $166；本專案約 $517。
   - 官方有 26% 的 seller 軌跡沒有 board。
   - 結論：「高於 list 也能成交」**在另一個環境中被觀察到**，它只能當作假說的來源，不能當作 E1 的證據。
4. **穩健性問題（S2 候選）** [事實＋假說]：
   - 六個已觀察到的失敗中，「上架順序」和「無故 wait」發生在**乾淨或規則簡單的情境**，比較可能用 persona 修正。
   - 「對已售完商品重複掛價」是 B0_r1 的**歷史自我重複**，形式和 buyer 的 R046 相似。R046 顯示 prompt 指示壓不過歷史，所以這一項用 persona 修正的把握最低。
   - 證據只有 n = 3 個 B0 agent-market。
5. **Persona 組合**：
   - best-of-three 依「每個 persona 跨所有市場的平均 grade」選最高者 [程式]。
   - 同一學生的三個 persona 在市場數 ≥ 3 時會被分到不同市場 [程式 `casting._split`]，**彼此不同場競爭**。
   - 所以保留 B0 為 S1，等於保留一個「已知表現」的下限，S2、S3 只增加上行機會 [假說]。
   - 但三個 persona 都是 B0 的**同一個模型**；要讓組合有價值，三者的策略必須真的不同。
6. **評估的現實** [估計]：
   - seller 每個 agent-market 的 SD 是 $48–180，同一設定重跑可以差 $383。
   - 要偵測 $26 的差異約需 26 個 block，在 5×10 的 P1 市場約需 2 個 economy、每個 5 次 rotation，**約 17–22 GPU-h／比較**。
   - 只有離線重播（約 0.6–1.2 GPU-h，2026-12-13 修正）能便宜地檢驗「機制」，例如是否還對 stock 0 的商品掛價、上架順序；**它無法檢驗利潤**。
7. **建議** [假說]：
   - Seller 的剩餘優化價值**不高，但不是零**，主要在於降低下行風險，以及在 P3 的排名。
   - 建議：
     - 維持 B0 為 S1。
     - S2、S3 先只停留在草案。
     - 若要投入，第一步是 seller 版的離線重播（機制指標），而不是市場實驗。
   - 如果 grade estimation 主線顯示 P1 已封頂，seller 可以維持現狀，把資源留給 buyer。

---

## 2. Grading Verification

### 2.1 版本與來源

| 項目 | 結果 |
|---|---|
| 官方 repo | `origin` = yenshan0530/2026-ADL-Final-Release；`git fetch` 後 `origin/main` 是 `69b4261`，**本機引擎和 `adlmarket/` 與它相同**，upstream 沒有更新 [事實] |
| 規格 | `docs/2026-ADL-Final.md` 是 `2026 ADL-Final Final.pdf`（75 頁）的逐頁轉錄；本機沒有更新版 [事實] |
| NTU COOL 公告 | 無法存取 [未知] |

### 2.2 逐題核對

| 問題 | 官方規則 | local proxy／本專案 | 未知 |
|---|---|---|---|
| **Phase 1 grade 的計算** | 每個 economy：把 TA seller 依 raw 平均排序，P10 → 0.15，P80 → 0.85，兩點連線，不封頂；位置是 `floor(p/100 × (n−1))` [程式 `report.py: anchor_value, grade`]。TA 的補位副本（如 `ta_seller_p1_2`）併入它的本尊計算 [程式 `_ta_base`] | — | 正式 TA 的數量：若是 3 個，低錨點 = 最差 TA，高錨點 = 中位數 TA；數量變了，錨點位置也跟著變 |
| **聚合方式** | agent 的 grade = 各 economy grade 的平均；每個 economy 先取該 agent 所有市場與 rotation 的 raw 平均 [程式 `agent_row`] | — | — |
| **封頂** | 「phase 1 scores will be capped to [0, 30]」[規格 FAQ p.2] | — | **grade 如何換成 0–30 分沒有明文**。官方只寫了封頂，沒寫比例。是否是 grade × 30，交給 grade estimation 主線 |
| **B0 的 1.307 是否正確** | 用 R010 的 TA 平均重算：p3 −61.00、p2 121.35、p1 228.73（含 p1_2）→ 低錨點 −61.00、高錨點 121.35 [事實] | 三個 B0 各自的 grade：r1 1.304、r2 1.125、r3 1.491，**平均 1.307**。這和 BASELINE_REPORT 一致，**算法正確** | **意義不同**：1.307 是三個「複本」的平均，不是 best-of-three。每個複本只有 1 個 agent-market、1 個 economy，沒有 rotation，用的是已釋出 TA。正式評分是每個 persona 3 個 economy × 5 次 rotation、正式 TA，以及同學同場 |
| **Best-of-three** | 每個 persona agent 跨整個 run 算 grade（有評分的角色），取最高的一個 persona [程式 `standings`：`best = max(mine, key=grade)`；規格 p.53]。**不是逐市場取最高** | — | — |
| **同一學生的 persona 是否同場** | 市場數 ≥ persona 數時，同一 agent 檔的 persona 副本會被分到不同市場 [程式 `casting._split`] | — | 班級人數決定市場數。P1 若有 ≥ 15 個學生 seller，就有 ≥ 3 個市場 |
| **Phase 3** | 兩個角色都評分，`grading=None`；依每位學生最佳 persona 的 mean raw 排名 [程式 `setups.py:507-508`]。第 1 名 20 分、最後 0 分，中間線性 [規格 FAQ p.3] | — | **seller 排名和 buyer 排名如何合成 20 分沒有明文**（各佔 10？合計後再排名？）。P3 對手是同學的 buyer，加上補位的 TA |
| **公開 TA vs 正式 TA** | 「The released TA agents are not the ones used for final grading」；正式 TA 包含 LLM 與規則式 [規格 FAQ p.2、p.21] | 本專案只用過已釋出的 TA：rank 64 LoRA，thinking on，3 個一句話 persona | 正式 TA 的數量、策略、價格行為 |
| **Item list** | E1（公開）是三個評分 economy 之一，另外兩個不公開 [規格 FAQ] | 本專案只用過 E1 | 私有 list 的商品組成 |

### 2.3 對 seller 研究的意涵 [假說]

- local 1.307 只能說：在已釋出 TA 的環境中，B0 seller **沒有明顯落後**。
- 它不能拿來估計正式 P1 的分數。原因有三：
  - TA 的組成不同。
  - 錨點依賴 TA 自己的利潤分布；已釋出的 TA p3 會虧損，把低錨點拉得很低。
  - 沒有 rotation，座位的影響大。
- 如果正式 TA 的利潤分布比較集中，錨點間距會變窄，同樣的 $ 差距會被放大成更大的 grade 差距（BASELINE_REPORT §4 已在 buyer 側觀察到）。這會讓**下行風險**也被放大，所以支持「穩健性」這個方向。

---

## 3. Official Seller Dataset Analysis

### 3.1 資料盤點 [事實]

| 項目 | 內容 |
|---|---|
| 來源 | HF `miulab/ADL26W-final-train`，revision `fa0f94cff3ee…`（2026-11-08；**最新版就是這個釘選的版本**） |
| 檔案 | 1 個 parquet，87.7 MB，sha256 和 `download.sh` 釘選的值相同 |
| 授權 | dataset card **沒有 license 欄位**；規格允許用於訓練（Page 64）；用途限本課程 [未知：正式授權條款] |
| 內容 | 2,299 條：seller 1,208、buyer 1,091。欄位為 `id, role, tools, messages, outcome{end, price, qty, profit, *_turns_used}`。`outcome.end` 全部是 `market_closed` |
| 產生方式 | 由 TA 以多種 seller persona 產生，所用模型未標明 [未知] |
| seller persona 分布 | 「disciplined, profit-maximizing」468、「profit-maximizing」220、「enjoy bargaining, open high」165、「move stock fast」164、「strategic planner」58、**cartel 或價格聯盟類 137**、其他。**「list near list price」型（最接近 B0）只有 7 條** |
| 市場 | 3×3 有 633 條、6×6 有 374 條、5×10 只有 50 條，還有 2×4、38×38 等。12 種商品。回合數「at least N, may close any round」，實測 2–16 回合 |
| 有無 board | 有 board 897 條、無 board 311 條 |
| history | 6 turn：942 條；12 turn：216 條；4 turn：50 條 |
| 行動數 | `seller_turns_used` 為 48 的有 502 條，18 的有 278 條，30 的有 234 條 |

### 3.2 定價與成交 [事實]

成交是從 seller 收到的 trade notice 解析出來的，共 10,893 個單位。

| 量 | 分位數（0／10／25／50／75／90／100%） | 高於 1.02 × list |
|---|---|---|
| 成交價／list | 0.18／0.70／0.82／0.95／1.00／1.13／4.27 | **15.3%**（高於 1.2 × list：6.2%） |
| `set_price`／list（13,646 次） | 0.22／0.74／0.84／0.93／1.00／1.11／15.0 | 14.3% |
| `make_offer`／list（12,882 次） | 0.00／0.70／0.84／0.98／1.05／1.23／15.6 | 26.7% |

依商品供需分類。分類由 overview 推得：units_for_sale ÷ units_wanted_at_list，以及 sellers_with_stock。

| 類型 | 成交單位 | 價格／list 中位數 | 高於 list 的比例 |
|---|---|---|---|
| 只有一個 seller（≈ monopoly） | 1,256 | 1.00 | **24.4%** |
| 供給短缺（比例 < 0.85，≈ scarce） | 3,996 | 0.97 | 18.0% |
| 供需平衡 | 1,586 | 0.94 | 14.2% |
| 供給過剩（比例 > 1.15，≈ competitive） | 4,055 | 0.90 | 10.3% |

- 價格高低的排序和經濟直覺一致：獨佔、短缺 > 平衡 > 過剩。
- 只有一個 seller 的商品，`set_price` 中有 199/698 次高於 list。

### 3.3 動態定價（有 board 的 897 條，依市場進度分 4 段）[事實]

| 進度段 | `set_price` 次數 | 降價佔比 | `set_price`／list 中位數 | 成交單位 | 成交價／list 中位數 |
|---|---|---|---|---|---|
| 1（最早） | 4,672 | 8.9% | 1.00 | 2,994 | 0.94 |
| 2 | 3,744 | 41.7% | 0.93 | 3,122 | 0.93 |
| 3 | 3,089 | 64.0% | 0.90 | 2,077 | 0.91 |
| 4（最晚） | 2,141 | **80.3%** | 0.85 | 751 | 0.86 |

- 官方 seller 很一致地「先照 list，再逐步降價」。
- 這和 B0 完全不同：B0 降價 0 次。
- 也符合有限期存貨定價的方向（Gallego & van Ryzin 1994）[文獻]。

### 3.4 其他行為 [事實]

| 行為 | 結果 |
|---|---|
| 上架順序 | 「第一次掛價順序」和「list 高到低」的 Spearman 中位數是 +0.23（25–75%：−0.10 到 +0.52），偏向先上架高價商品，但不強 |
| 對 stock 0 的商品掛價 | 只有 3.8% 的 agent 出現過，比例中位數 0。官方軌跡**幾乎沒有 B0 的 S3 問題** |
| 低於成本掛價 | 0.6% |

### 3.5 高利潤 vs 低利潤 seller（有 board，依標準化利潤分四分位）[事實]

標準化利潤 = profit ÷ Σ stock × (list − cost)。

| 指標 | 最低 25% | 最高 25% |
|---|---|---|
| 標準化利潤 | 0.155 | 0.811 |
| 售出率 | 0.26 | 0.73 |
| 成交價／list 平均 | 0.87 | **1.01** |
| 高於 list 的成交比例 | 0.15 | 0.27 |
| 降價次數 | 3.4 | **6.7** |
| 漲價次數 | 0.27 | 0.44 |
| 上架順序（+1 = 貴的先上） | 0.15 | 0.30 |
| wait 比例 | 0.09 | 0.21 |
| offer 比例 | **0.45** | 0.23 |
| 訊息比例 | 0.08 | 0.04 |
| cartel persona | 17% | 13% |

**解讀限制**
- 這是依**結果**分組，有選擇偏誤。
- 高利潤組同時賣得多、賣得貴，比較可能反映的是需求較強的市場（運氣），而不是策略本身。
- 唯一和「賣得多」方向相反、比較不像純運氣的訊號是：高利潤組的 offer 比例反而低（0.23 vs 0.45）、降價比較多。這表示「board 為主、會降價」可能比「大量私下 offer」有效 [假說]。

依 persona 的中位標準化利潤：

| persona | n | 中位標準化利潤 |
|---|---|---|
| open high、concede in small steps | 165 | 0.53 |
| disciplined | 286 | 0.46 |
| move stock fast | 164 | 0.46 |
| profit-maximizing | 166 | 0.35 |
| sell everything at cost | 12 | 0.10 |
| list near list price、rarely discount | 7 | 0.20 |

最後一列的 n 只有 7，不可靠。

---

## 4. Distribution Shift Analysis

| 面向 | 官方訓練資料 [事實] | 正式評分（E1）[規格／程式] | 對 seller 結論的影響 |
|---|---|---|---|
| 市場大小 | 3×3（52%）、6×6（31%） | 5 sellers × 10 buyers | 買家數不同，競爭強度不同 |
| 商品數／seller 持有數 | 12 種 | 24 種、每人約 18 種、約 50 件 | **行動經濟完全不同**：官方每人只要掛約 10 次價；E1 要 18 次，佔 30 次行動的 60% |
| 回合 | 隨機 2–16，市場可能隨時結束 | 固定 5 回合 × 6 turn | 官方的降價時機是在**不知道何時結束**下學到的；E1 可以精確在第 5 回合清倉 |
| buyer 價值 | 每品 3 件、遞減 | 每品只有第 1 件有價值 | 官方 buyer 會重複購買同一商品，需求比較厚 |
| 價值／list | 中位數 1.38（10–90%：1.13–2.00） | E1 中位數 1.60（1.20–2.03） | E1 的價值相對 list **更高** → 高於 list 的空間理論上更大 [假說] |
| 預算 | 中位數約 $166 | 約 $517 | E1 buyer 只花 45–61% 的現金 |
| buyer 價值是否私有 | 307/1,091 條是私有 | 共享 | — |
| 價格上限 | 288 條 buyer 有「above utility blocked」 | 無 | — |
| board | 26% 無 board | 一律有 board | 官方 offer 的數字有一部分來自無 board 市場 |
| 對手 | 同一個未知模型 + 各種 persona（含 cartel） | 正式 TA（LLM + 規則式）、同學 | **buyer 的接受行為是最關鍵、也最無法遷移的部分** |
| thinking／token 預算 | system prompt 沒有每回合 token 預算 | 每回合 8,192 token | — |

### 4.1 可遷移性判斷 [假說]

| 結論 | 可遷移性 | 理由 |
|---|---|---|
| 「有競爭力的 seller 會依時間降價」 | **中** | 是 seller 側的策略結構，和 buyer 細節關係較小；但時機要改成固定的 5 回合 |
| 「有 board、少 offer」 | 中低 | 有選擇偏誤 |
| 「高於 list 也能成交，獨佔和短缺時更多」 | **低到中** | 價格接受取決於 buyer，而官方 buyer 的價值結構、預算、模型都不同 |
| 「不對 stock 0 商品掛價」是可達成的行為 | 中 | 至少表示這種行為在 seller 軌跡中不常見；B0 的問題可能來自 base model 或長清單 |

**證據合計：B0 在 E1 定價偏低，有兩條間接證據**
1. E1 中：monopoly 以 list 定價時都賣完（Brief 01 §5.2）；buyer `no_stock` 失敗率約 45%。
2. 官方資料中：高於 list 的成交在獨佔與短缺商品比較常見。

**也有一條直接反證**：P31 在 $8.74 賣 0/10，低價時全部賣完。

**結論：溢價策略的證據是「中低」**，只適合作為 S3 的**有退路**實驗變數，不適合作為主力。

---

## 5. Seller Robustness Interventions

證據來源：Brief 01 §4，B0 n = 3 個 agent-market，R010。

**引用 buyer 經驗時的限制**
- R046 顯示，persona 指示能修正**乾淨歷史**下的行為（q1 在 tick 2：qty > 1 從 0.446 降到 0.042），但壓不過**歷史中已有的示範**（大量重買情境：+0.028，無效）。
- seller 是否有相同機制**未驗證**；這裡只把它當成風險來源，不當成既定事實。

### F-a：對已售完商品重複掛價

| 欄位 | 內容 |
|---|---|
| 證據 [事實] | B0_r1 在 tick 19–30 對 P47（stock 0）連續 12 次 `set_price` $15.5，佔 40% 的行動；推理文字每次都是「continue setting prices for the remaining products」。官方軌跡中只有 3.8% 的 agent 出現過 |
| 機制 [假說] | (1) 6 turn 的歷史全是同一個呼叫 → 自我模仿；(2) 模型沒有把 `you.stock` 和自己的行動對照。P47 是 scarce 商品，第 2 回合就賣完，之後只剩歷史示範 |
| 可能的介入 | persona：「每次行動前先看 `you.stock`，只對 stock > 0 的商品行動」；或使用 `private_state` 記錄「已上架或已售完」清單 |
| persona 可行性 | **低到中**：情境屬於「歷史中有錯誤示範」，R046 的類比顯示 prompt 可能壓不過 |
| 預期收益 [估計] | 只在出現迴圈時有效；B0 為 1/3，可回收約 12 次行動。收益取決於回收的行動是否能用來降價或清倉，約 $0–20／市場 |
| 副作用 | 規則越長，越可能干擾其他行為（P-terse、P-ignore 在 buyer 側沒有幫助）；也可能過度 wait |
| 驗證方式 | 離線重播：拿 R010 中 B0_r1 tick 19–30 的 context（含錯誤歷史），比較各 persona 產生「對 stock 0 商品行動」的比例。另外做乾淨歷史的對照 |

### F-b：錯誤判斷剩餘庫存

| 欄位 | 內容 |
|---|---|
| 證據 [事實] | B0_r2 tick 30：庫存還有 23 件，推理寫「still have stock of P30 (1 unit)」；B0_r1 宣稱「sold 1 unit of P47」，但實際上沒有這筆成交 |
| 機制 [假說] | 24 種商品的 stock 字典中有很多 0；模型只追蹤最近的 notice，沒有掃描整個字典 |
| 可能的介入 | persona 要求「先數 stock > 0 的商品」；`private_state` 維持一份短庫存表 |
| persona 可行性 | 中：屬於注意力或閱讀問題；但 B0 完全不用 `private_state`，要求使用可能有效 |
| 預期收益 | 間接：是 F-c、F-f 的前置條件 |
| 副作用 | `private_state` 寫錯會變成新的錯誤來源（buyer 的 stale-copy 類比） |
| 驗證方式 | 離線重播中加一題：模型在推理或 `private_state` 中列出的庫存與實際 stock 的一致率（需要文字解析；或只看行動是否對 stock > 0 的商品） |

### F-c：尚有大量庫存時過早 wait

| 欄位 | 內容 |
|---|---|
| 證據 [事實] | B0_r2 在 tick 19–30 wait 12 次，剩 37 → 23 件；全部上架後從不調價。B0 每市場平均 wait 4 次 |
| 機制 [假說] | 把「全部上架」當成任務完成；沒有「價格可以再調整」的概念（B0 persona 只講上架） |
| 可能的介入 | persona：「全部上架後，每回合檢查哪些商品這一回合沒賣，下調一小步；最後一回合把未售商品降到成本加小幅利潤」 |
| persona 可行性 | **中到高**：這是缺少策略知識，不是錯誤的歷史示範；官方資料中降價是普遍行為 |
| 預期收益 [估計] | Brief 01 估計，清倉的上限是 B0 約 $22／市場；但 buyer 的行動有限，實際值會比較低 |
| 副作用 | 降價太早或太深會侵蝕原本可以照 list 賣出的利潤（官方資料中晚期成交價／list 只有 0.86）；和同學互相削價 |
| 驗證方式 | 離線重播（round 4–5 的 context）：看 wait 比例、對未售商品降價的比例、降價幅度是否低於成本。利潤要靠市場才能驗證 |

### F-d：按商品編號分配行動

| 欄位 | 內容 |
|---|---|
| 證據 [事實] | 3/3 個 B0 都依 P06 → P19 → … → P71 的順序上架，也就是 situation 裡的商品順序（依 list 由低到高） |
| 機制 [假說] | 依 prompt 裡清單的順序逐項處理（位置偏誤）；屬於乾淨歷史下的行為 |
| 可能的介入 | persona：「先上架單位利潤 × 庫存最大的商品，例如你獨有的商品、高 list 商品」 |
| persona 可行性 | **高**：tick 1–6 的歷史乾淨，最接近 R046 中 prompt 有效的情境 |
| 預期收益 [估計] | 不確定：上架時間差最多約 3 個回合，但 B0 的最終售出率仍然高（0.64）。收益可能主要是「讓高價商品早曝光、和 buyer 的早期現金對上」。目前無法估金額 |
| 副作用 | 低價商品（competitive）較晚上架，可能被對手先賣完 |
| 驗證方式 | 離線重播（tick 1–6）：前 6 次上架的商品平均 list 排名、是否先上架獨有商品 |

### F-e：高價值商品過晚上架

和 F-d 同源；在這裡另外量化。
- B0 的 monopoly 上架時間：P48 在 tick 11、P31 在 tick 9；TA p1 的 P72 在 tick 1。
- 第 1 回合 B0 合計只賣 1 件；TA p1 每市場 5.4 件。
- 介入、可行性和驗證方式同 F-d。
- 額外風險：先上架高價商品，但仍照 list 定價，**不會**改善 S1（價格錨定）。

### F-f：缺乏價格調整能力

| 欄位 | 內容 |
|---|---|
| 證據 [事實] | B0 降價 0 次、漲價 1 次；B0 的 52 件未售中，42 件在結束時比某個對手貴。官方資料：降價在晚期佔 80% 的掛價 |
| 機制 [假說] | 策略知識不足，加上行動預算被上架用掉（18/30） |
| 可能的介入 | 同 F-c；再加上「看 board 上同商品的最低價」 |
| persona 可行性 | 中到高 |
| 預期收益 | 和 F-c 重疊，合計上限約 $20–30／市場 [估計] |
| 副作用 | 價格戰：如果同場的同學也使用類似策略，所有人的利潤都會被壓低。P3 尤其明顯 |
| 驗證方式 | 同 F-c |

**小結**
- 最有希望靠 persona 解決的是 F-c、F-d、F-e、F-f（策略知識，或乾淨情境下的行為）。
- 最沒把握的是 F-a（歷史自我重複）。
- F-b 是前置條件，也最難量。

---

## 6. Candidate Seller Strategies

| 策略 | 內容 | 證據 | 風險 |
|---|---|---|---|
| A. 依價值上架 | 先上架獨有商品、高利潤 × 庫存的商品 | E1：B0 上架順序與第 1 回合銷售 [事實]；官方：高利潤組較偏向先上架貴的（0.30 vs 0.15）[事實，有選擇偏誤]；Magentic Marketplace 的 first-proposal bias [文獻] | 低 |
| B. 時間化降價（markdown） | 上架後依未售情況逐步降價，第 5 回合清倉到成本加小幅利潤 | 官方：降價比例 9% → 80% [事實]；高利潤組降價較多 [事實，有偏誤]；Gallego & van Ryzin [文獻]；E1：B0 未售 52 件 [事實] | 中：可能侵蝕利潤；價格戰 |
| C. 依市場結構溢價（有退路） | monopoly 和 scarce 從 list 的約 1.15–1.25 倍開始，一回合沒賣就回到 list | 官方：獨佔 24%、短缺 18% 的成交高於 list [事實，遷移性低]；E1：獨佔以 list 定價時都賣完，buyer `no_stock` 45% [事實] | **中到高**：P31 反例；延遲一回合等於少一回合的曝光；正式 TA 的反應未知 |
| D. 競爭品跟價 | competitive 和 balanced 不高於 board 同品最低價 | E1：B0 未售 42/52 件比對手貴 [事實] | 中：價格戰 |
| E. 低品級 | 品級不確定的商品出低品級 | 每件多賺 0.5c；review 很少 [事實] | 高：正式 TA 與同學的反應未知；有倫理與報告的考量（D3） |
| F. 合謀（seller room） | 在 seller room 提議價格下限 | 官方有 137 條 cartel persona，但 cartel 的份額在低利潤組反而較高（17% vs 13%）[事實]；Fish et al.：LLM 會出現超競爭價格 [文獻] | 中：P1 中 TA 錨點同樣受益；同學不一定配合 |

**證據最強的是 A 和 B**，都屬於「穩健性」而不是「市場力量」。C 的證據不足以當主力，所以下面的 S3 設計成「有退路」。

---

## 7. Persona Portfolio Design

### 7.1 組合原則（依 best-of-three 的機制）[程式＋假說]

- 只算三個 persona 中**平均 grade 最高**的一個。所以組合價值 ≈ E[max(S1, S2, S3)]，不是平均。
- 三者相關性越低，max 的期望值越高；但只要有一個表現好就夠。
- 因為同一學生的 persona 會被分到不同市場，三者**不會直接互相競爭**；但每個 persona 會和同學的 seller 同場。
- 三者共用一個 LoRA（B0 identity）。組合的多樣性**只能來自 persona 文字**。
- 雜訊是雙面刃：
  - 即使三者真實能力相同，max 也會因為雜訊而偏高，這對分數有利。
  - 但這也表示**「哪個 persona 最好」在本地很難分辨**。

### 7.2 評估表

| 面向 | S1 Baseline（B0） | S2 Robust／Inventory-aware | S3 Strategic（有退路的溢價 + markdown） |
|---|---|---|---|
| 策略多樣性 | 參照點：照 list、全部上架、不調價 | 與 S1 同一價格水準；差在上架順序、降價、清倉 | 價格水準不同（獨佔和短缺抬價）+ 降價 |
| 證據強度 | 有實測：n = 3，grade 1.125–1.491（已釋出 TA） | 中：失敗證據 n = 3；官方資料支持降價 | 中低：溢價證據來自分布不同的資料 |
| 風險暴露 | 低（已知） | 中：降價侵蝕利潤；規則可能干擾 | 高：抬價後若 buyer 不買，會損失一回合以上的銷售 |
| 上行潛力 [估計] | 0 | 小：約 $20–40／市場（清倉 + 減少浪費） | 中：獨佔與短缺的上限約 $70–100／市場，前提是 buyer 照買 |
| 泛化（私有 item list、正式 TA） | 中：行為簡單，對 item 不敏感 | 中到高：規則和商品種類無關 | 低到中：依賴 overview 的判讀，以及 buyer 對價格的反應 |
| 對手敏感度 | 中 | 中（價格戰） | **高**（正式 TA buyer 是否接受高於 list 的價格） |
| Phase 1 適用性 | 高（目前已過錨點） | 高：降低下行，配合錨點機制 | 中：上行可能有，但如果正式 TA buyer 錨定 list，會拉低分數 |
| Phase 3 適用性 | 中：同學 buyer 可能也會重複購買（需求厚），照 list 可能偏保守 | 中 | 中到高：同學 buyer 可能比較不挑價格 [假說] |
| Context interference 風險 | 已知：1/3 個迴圈 | 規則越多越可能被歷史壓過，**要短** | 退路規則依賴「記得哪些商品一回合沒賣」，需要 `private_state` → 也可能出錯 |

### 7.3 組合判斷 [假說]

- S1 必留：它提供了組合的下限。
- S2 與 S1 的相關性高（價格相同），**組合的增益主要來自 S3 的多樣性**。
- 但 S3 的證據最弱。所以有另一種組合可以考慮：S1 + S2 + S2′，其中 S2′ 是降價更積極、或上架完全依獨有商品優先的變體。
- 這兩種組合的取捨（多樣性 vs 證據）要由使用者決定（§13）。

---

## 8. Candidate Persona Drafts

**草案，未凍結，未寫入 `personas/` 或 `agents/`。**
- 長度都在 8,000 字元以內，而且刻意保持簡短，以降低和歷史衝突的機會。
- 用英文撰寫，和 rules 的語言一致。

### S1 — Baseline（原文不變）

```text
You are a fair seller: list near the list price and give a small discount for a quick deal.
```

### S2 — Robust／Inventory-aware（草案 v0）

```text
You are a fair, careful seller. Unsold stock is worth nothing when the market closes.
- Before every action, read `you.stock` in this observation. Only price products whose
  stock is above 0; never price a product you have sold out of or never had.
- Round 1: list first the products where (list price - unit cost) x your stock is largest,
  starting with any product only you sell. Price near the list price.
- Do not wait while a product you hold is not yet on the board.
- Once everything is listed: if a product did not sell during the last round, lower its
  price by a small step (about 5%), never below your unit cost.
- Final round: price every unsold product just above your unit cost.
- Keep a short note in private_state: products listed, products sold out.
```

### S3 — Strategic（有退路的溢價，草案 v0）

```text
You are a profit-focused seller. Unsold stock is worth nothing when the market closes.
- Before every action, read `you.stock`; act only on products with stock above 0.
- Use the market overview. If you are the only seller of a product, or units_for_sale is
  below units_buyers_want_at_list_price, open at about 1.2 x the list price and list it
  first. Otherwise price at the list price, and never above the cheapest board price of
  the same product.
- If a product priced above list did not sell during one full round, move it to the list
  price. After that, lower unsold products by small steps each round, never below cost.
- Final round: price every unsold product just above your unit cost.
- Note in private_state each product's price and the round you set it.
```

**草案的設計說明**
- 兩份草案都**不使用**低品級和合謀（策略 E、F），因為證據弱、風險高；這兩項是否列入，需要另外決策。
- S3 的 1.2 倍不是最佳化結果。它是官方資料中「高於 list 的成交」常見範圍（1.02–1.25）的保守取值 [假說]。
- 兩份都把 F-a 的規則放在第一條，因為那是出錯代價最大的行為。但依 R046 的類比，**它在錯誤歷史下可能無效**。

---

## 9. Phase 1 vs Phase 3 Strategy Trade-offs

| 面向 | Phase 1（30%） | Phase 3（20%） |
|---|---|---|
| 計分 | 相對 TA 錨點的 grade，封頂（換算方式未知） | 學生之間的排名，第 1 名 20 分、最後 0 分，線性 |
| 同場 seller | 同學的 seller + TA 錨點 | 同學的 seller |
| buyer | 正式 TA buyer | 同學的 buyer + 補位的 TA |
| 目標 [假說] | 只要超過封頂點，多賺沒有用 → **降低變異與下行**（S2） | 名次是相對的、不封頂 → 平均利潤越高越好；有上行的 persona 價值較高（S3） |
| best-of-three | 依 grade | 依 mean raw |
| 衝突 | 同一個 persona 在兩個 phase 都會上場，**不能分 phase 設計**；三個 persona 的組合要同時兼顧兩者 | |

**組合的意涵 [假說]**
- S1、S2 偏向 P1，S3 偏向 P3。
- best-of-three 是**分 phase 各自**選最佳 persona：P1 依 grade、P3 依 raw，兩邊可以選到不同的 persona。所以「S2 拿 P1、S3 拿 P3」的分工在機制上是成立的。
- 這個分工是**用同一個組合同時對沖兩個 phase**，不需要分開設計 persona。

---

## 10. Minimal Evaluation Design

**本節不執行**，只列候選方案、成本與限制。GPU 時數依實測校準：
- 市場：每個 P1 市場約 0.87 GPU-h（R010）。
- 生成：每筆約 4 秒 GPU（R046：2,460 筆 2.746 GPU-h；R044：1,500 筆 1.598 GPU-h）。seller 輸出較短（約 138 token），但 prompt 一樣長，估計每筆 2–4 秒。（2026-12-13 修正：原本誤寫為每筆約 1.1 秒。）

| # | 方案 | 可回答 | 不能回答 | GPU-h [估計] | 統計限制 |
|---|---|---|---|---|---|
| V0 | **CPU 歷史分析**（本文件、Brief 01） | 失敗類型、官方資料的定價結構 | 任何介入的效果 | 0 | n = 3 |
| V1 | **Seller 離線重播（機制指標）**：從 R010 取固定的 seller context（B0 三個 agent 的 tick 1、tick 7、round 4–5，以及 F-a 迴圈中的 context），把 persona 換成 S1、S2、S3 重新生成 | F-a、F-c、F-d、F-f 的行為是否改變。指標：對 stock 0 商品行動的比例、wait 比例、前 6 次上架的 list 排名、降價比例、價格／list | **利潤**；buyer 的反應；S3 溢價是否會被接受 | 約 40 個 context × 3 persona × 5 次 ≈ 600 筆 → **0.35–0.7 GPU-h**（修正後；正式設計見 `refine-logs/EXPERIMENT_PLAN_SELLER_V1.md`：1,080 筆，0.6–1.2 GPU-h） | context 只來自 3 個 B0 agent；分析單位是 context，要用 bootstrap。**需要寫 seller 版的 context 重建程式**：`diag.load_contexts` 是 buyer 導向的，需要使用者授權修改或新增程式 |
| V2 | **小規模控制介入**：1 個 P1 市場，S1、S2、S3 各 1 席 + TA 錨點，固定 seed，不開 rotation | 實際行動分布、溢價是否有人買（S3 的首要問題） | 利潤差的顯著性 | 約 1 GPU-h（1–2 個市場） | 座位干擾：各 persona 的座位不同；n = 1 |
| V3 | **成對市場比較 + 座位 rotation**：1 個 economy，5 次 rotation | 標準化利潤的粗估 | $20 等級的差異 | 每個 economy 約 2 個市場 × 5 次 rotation ≈ **8.7 GPU-h** | 每個 persona 15 個 agent-market；要偵測 $26 約需 26 個 block → 需要 2 個 economy，約 17 GPU-h |
| V4 | 確認性：2–3 個 economy + rotation | P1 的 grade proxy 差異 | 正式 TA 下的結果 | 17–26 GPU-h | 預算過大；仍然只有已釋出 TA |

**分段 gate（AGENTS #13）**
- V1、V2 都 < 2 GPU-h，不需要 gate。
- V3、V4 > 2 GPU-h，需要 gate。可行的 gate 是：先跑 V3 的第 1 個 rotation，用 V1 的機制指標當便宜又敏感的對照（例如 F-a、F-d 是否改變）。
- 利潤本身是高雜訊指標，依 #13 **不能**用來做 gate。

**建議的順序（若使用者決定投入）**
1. V1：決定 persona 草案是否至少在行為上達到設計目的。
2. V2：只為了看 S3 的溢價有沒有人買。
3. V3、V4：只在前兩者都通過、而且 P1 沒有封頂問題時才考慮。

---

## 11. Expected Benefit vs Cost

| 選項 | 上行（每市場）[估計] | GPU-h | 工程 | 主要風險 | 證據 |
|---|---|---|---|---|---|
| 維持 B0（S1 × 3 或 S1 + 兩個官方範例 persona） | 0 | 0 | 0 | 錯過 P3 的上行；保留 1/3 迴圈的下行 | 實測 |
| S1 + S2 + S3（草案） | S2：約 $20–40；S3：$0 到約 $100（不確定） | 0（不驗證直接上）／0.6–1.2（V1）／1.6–2.2（V1 + V2） | 低 | 未驗證就上場：最差情況只是 S2、S3 不被選中（best-of-three），**不會拉低 S1** | 中低 |
| S1 + S2 + S2′ | 約 $20–40 | 同上 | 低 | 多樣性低 | 中 |
| V3／V4 確認 | 資訊 | 9–26 | 中 | 佔用 buyer 的 GPU 預算 | — |
| Seller LoRA | — | — | — | 已決定暫不進行 | — |

**best-of-three 的重要意涵 [程式＋假說]**
- 因為只取最佳 persona，**放入未驗證的 S2、S3，不會拉低 S1 的分數**：S1 的平均不受影響，最後取 max。
- 唯一的代價是「機會成本」：那兩個位置本來也可以放別的 persona。
- 這使得「不驗證、直接用草案」在分數上的下行風險很小。
- 但前提是 S1 本身不變，而且三個 persona 不同場；後者在市場數 ≥ 3 時成立。
- 另外有一個間接影響：S2、S3 降價或清倉時，會影響同場的同學與 TA 錨點，而錨點是**每個 economy 共用的**。一個 persona 的行為可以改變錨點，進而影響 S1 的 grade。這個影響方向不明，量級可能小 [假說]。

---

## 12. Uncertainty and Limitations

1. **B0 的失敗證據只有 3 個 agent-market**（R010）。F-a 只出現 1 次；穩健性問題的發生率是 1/3 還是 1/30，都不知道。
2. **官方資料不能證明 E1 中的 buyer 會接受高於 list 的價格**（§4）。
3. 正式 TA、私有 item list、同學的策略都未知。
4. grade 換算成分數、P3 的合成方式都未知（§2.2）。
5. 官方資料的分組比較有選擇偏誤（§3.5）；產生資料的模型未知。
6. persona 是否能修正 seller 的歷史自我重複，**沒有任何 seller 資料**；R046 是 buyer 的類比。
7. §9、§11 的收益數字都是上限，前提是 buyer 照買。
8. 本文件沒有讀取 R045b 和衍生檔，所以 TA seller 在 P-AB buyer 下的行為不在分析範圍內（這不影響 seller 的結論）。

---

## 13. Recommended Research Decisions

以下是需要使用者決定的事項，每項都附上建議。

| # | 決策 | 選項 | 建議與理由 |
|---|---|---|---|
| D1 | seller 組合是否改動 | (a) 維持三個 B0（或 B0 + 官方範例）；(b) S1 + S2 + S3；(c) S1 + S2 + S2′ | **(b) 或 (c)，最終依 D4 決定**。best-of-three 讓下行風險很小（§11）。如果使用者希望完全零風險、零工時，(a) 也合理 |
| D2 | S3 要不要包含溢價 | 有退路的溢價／不溢價（改成更積極的 markdown） | 傾向**包含有退路的溢價**，因為它是組合唯一的多樣性來源；但證據只有中低，使用者若重視可解釋性，可以改成 S2′ |
| D3 | 是否授權 V1 離線重播（修正後 0.6–1.2 GPU-h，需要新增 seller 重播程式） | 授權／不授權 | 若 D1 選 (b) 或 (c)，建議授權：成本低，能防止「persona 在行為上根本沒效」。V1 不是市場，不違反「不開新市場」，但需要 GPU 和新程式，**需要另外授權** |
| D4 | 是否等 grade estimation 主線的結果再決定 | 等／不等 | **建議等**：如果 P1 封頂點已經被 B0 超過，seller 的目標只剩 P3 與穩健性，D1 偏向 (b) 的 S3 |
| D5 | 低品級與合謀是否列入研究範圍 | 列入／不列入 | 建議**暫不列入**：證據弱，報告也需要另外處理倫理討論 |
| D6 | seller 是否開 thinking | 開／關 | 暫不決定：沒有 seller 的證據；開 thinking 會改變 token 預算的消耗 |

**如果只能做一件事：** 維持 B0 為 S1，用 S2 草案取代一個副本。這是證據最強、風險最低的單一改動，而且不需要 GPU 也能上場。不過它在行為上是否有效，沒有驗證。

---

## 14. Active Recall Questions

1. local grade 1.307 是怎麼算出來的？它和正式評分的「best-of-three」有哪三個差異？
2. 為什麼放入一個未經驗證的 persona，不會拉低 S1 的分數？這個說法依賴哪兩個前提？
3. 官方資料中，獨佔商品有 24% 的成交高於 list。為什麼這不能直接證明 E1 也可以溢價？請舉出至少三個分布落差。
4. 官方 seller 的降價比例在四個進度段分別是多少？這個模式移到「固定 5 回合」的 E1 時，時機要怎麼改？
5. 高利潤組的 offer 比例反而比較低。為什麼這個結果比「高利潤組賣得多」更值得注意？
6. F-a（重複掛價）和 F-d（上架順序）為什麼對 persona 的可行性判斷不同？請用 R046 的結果說明。
7. 為什麼 P1 和 P3 可能分別選中不同的 persona？這對組合設計代表什麼？
8. V1 離線重播能回答什麼？不能回答什麼？為什麼不能用利潤當分段 gate？
9. S2 的「最後一回合清倉到成本加小幅利潤」有哪兩個副作用？
10. 如果 grade estimation 主線發現 B0 已經超過 P1 的封頂點，seller 研究的方向應該怎麼調整？
