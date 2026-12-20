# Grade Estimation & Performance Benchmark — Phase 01

日期：2026-12-12。範圍：只用 CPU 重新分析既有資料；沒有啟動任何市場或 GPU 運算，也沒有修改模型、persona、市場規則或訓練程式。
分析腳本：`tmp/grade_estimation/grade_proxy.py`、`grade_proxy2.py`、`grade_curve.py`（未進版控；亂數 seed 寫在腳本裡）。

**標記說明**（全文通用）

| 標記 | 意義 |
|---|---|
| **[Official]** | 官方文件或評分程式直接規定 |
| **[Proxy]** | 用公開 TA agent 和既有市場紀錄算出的代理分數。**不是正式成績** |
| **[Scenario]** | 在明確寫出的假設下做的情境估計 |
| **[Unknown]** | 目前的資料無法合理推導 |

> 公開的 TA agent **不是**正式評分用的 TA（官方 FAQ p.2）。本報告的每個 [Proxy] 數字都建立在「正式 TA 的分數分布和公開 TA 相近」這個假設上；這個假設本身是 [Unknown]。

---

## 00. 更正：Checkpoint 2 正式成績校正（2026-12-20）

> 本節取代下面各節裡「正式 TA ≈ 公開 TA」的估計。§0 第 5 點「沒有 Checkpoint standings」已不成立：使用者 2026-12-20 提供了 Checkpoint 2 的成績與全班成績表（TA 公告的 Google Sheet）。本節只記全班的統計量，不記其他同學的學號或個別成績。

### 00.1 我們的 Checkpoint 2（交的是 baseline：B0 seller ＋ B0 buyer）[Official]

| 部分 | 分數 | grade | 名次（共 122） | 平均 raw |
|---|---|---|---|---|
| Phase 1 seller | 21.68／30 | 0.7227 | 101 | $215.7 |
| Phase 2 buyer | 9.29／30 | 0.3096 | 118 | $98.03 |
| Phase 3 | 1.74／20 | — | seller 111、buyer 112 | $132.44／$64.01 |
| 程式合計 | 32.7／80 | | 113 | |

- Phase 3 = seller 與 buyer 名次分數的平均；名次分數 = 20 × (122 − 名次) ÷ 121（兩個名次都對得上，所以全班 122 人）。

### 00.2 raw → grade 的換算（全班 122 人線性回歸）[Official 資料、Proxy 擬合]

| Phase | grade ≈ | 殘差 SD | grade 0.15 | grade 0.85 | grade 1.0（滿分） |
|---|---|---|---|---|---|
| P1 seller | −0.1061 ＋ 0.003757 × raw | 0.010 | $68 | $254 | **$294** |
| P2 buyer | −0.2071 ＋ 0.005281 × raw | 0.002 | $68 | $200 | **$229** |

- 殘差幾乎是 0：三個 economy 的錨點對全班一樣，所以「平均 raw → grade」是一條確定的直線。我們自己的殘差是 +0.018（P1）、−0.001（P2）。
- **正式 TA 遠比公開 TA 強，尤其 buyer。** 本機公開 TA buyer 在 L1 市場平均約 $77；正式評分的 buyer 錨點在 0.85 是 $200。原本報告估的「Phase 2 ≈ 30／30（公開 TA 尺度）」與「Phase 1 ≈ 28–30」都太樂觀。

### 00.3 全班分布（Checkpoint 2）[Official]

| raw | P10 | P25 | 中位數 | P75 | P90 |
|---|---|---|---|---|---|
| P1 seller | 174.8 | 270.1 | 348.2 | 397.6 | 425.8 |
| P2 buyer | 142.5 | 195.4 | 211.6 | 222.4 | 231.3 |
| P3 seller | 133.2 | 184.2 | 229.3 | 257.6 | 287.4 |
| P3 buyer | 70.9 | 116.2 | 141.7 | 167.1 | 179.8 |

- P1 滿分 82 人、P2 滿分 19 人。我們的 B0 seller（$215.7）與 B0 buyer（$98）都落在全班最後 15%。

### 00.4 目前的估計（Champion 候選 R093 buyer ＋ B0 seller）[Scenario]

- 對照依據：同一個 B0 buyer 本機 R045a 平均 $89、Checkpoint 2 是 $98，本機 raw 與正式市場的 raw 尺度接近；R083／R088 在 6 場 E4–E6 市場平均約 $137，R093 在 E6 兩場 $139（與 R088 分不出差異）。所以 R093 正式 raw 估 **$125–160**，中間 ≈ $142。
- P3 buyer raw 用全班 P3 buyer raw 對 P2 raw 的回歸（斜率 0.80，相關 0.78），加上我們自己的殘差；名次假設同學維持 Checkpoint 2 的水準。

| R093 的 P2 raw | P2 grade | P2 分數 | P3 buyer raw | P3 buyer 名次 | P3 分數（seller 維持 1.82） |
|---|---|---|---|---|---|
| $125 | 0.453 | 13.6 | ≈ 86 | 107 | 2.15 |
| $142 | 0.543 | **16.3** | ≈ 99 | 101 | 2.65 |
| $160 | 0.638 | 19.1 | ≈ 114 | 94 | 3.22 |

- **程式部分合計 ≈ 21.7 ＋ 16.3 ＋ 2.7 ≈ 40.7／80**（範圍約 37–44），比 Checkpoint 2 的 32.7 多約 8 分。報告 20 分另計。
- 偏高的風險：同學到期末也會進步（只影響 P3 名次）；正式市場的對手是同學的 buyer，搶購比本機激烈。偏低的風險：本機對手裡有 3 個重複購買的 B0，干擾了 L1。
- P2 要拿滿分需要 $229；全班中位數 $212。R093 估計 $142，仍落在 P10（$142.5）附近。

### 00.5 對研究方向的影響

1. **buyer 和同學差距很大（約 $70），不是調一點能補上的。** 依 AGENTS.md 第 9 條，下一步應先分析高分 buyer 的行為和我們差在哪裡（例如每回合成交量、出價方式、議價），不是繼續微調 R093。
2. **seller 也落後很多**（$216，全班中位數 $348；滿分線 $294）。Phase 1 還有 8.3 分、Phase 3 的 seller 名次也還有空間，值得投入。
3. **差距在每單位的價值，不在買得多少**（Phase 2 表，366 個 buyer agent，每 agent 15 個市場）：P2 raw ≥ $220 的 agent 每市場買 20.0 單位、每單位淨得 $11.5、normalized 0.545；$190–220 的是 18.8 單位、$11.1；我們的 B0 三個 persona 是 17.9–22.9 單位、每單位 $3.0–5.5、normalized 0.16–0.23。買的量和同學差不多，但買到的東西價值低（重複購買、出價太高）。R093 已修掉重複購買與收尾亂買，下一步要量的是它在正式尺度下每單位的價值。
4. 助教觀察：訓練過的 LoRA 三個 persona 之間的 grade 差中位數只有 0.094（$17.9），不要期待「三個 persona 取最好的」帶來額外分數。

## 0. 先講結論

1. **Seller（Phase 1，30 分）在公開 TA 尺度下已經接近滿分。** B0 seller 每個市場平均賺 $240，高於公開 TA seller 的 P80 錨點（$121–208）。代理成績是 1.13–1.49，超過 1.0 的部分會被截掉。剩下的風險在於正式 TA 比公開 TA 強多少，這一點目前是 [Unknown]。
2. **Buyer（Phase 2，30 分）目前幾乎拿不到分。** B0 buyer 平均 surplus 是 $89（R045a），比公開 TA buyer 的中位數 $156.5 低 $67。模擬正式流程後，期望分數約為 **1–6 / 30**。
3. **Buyer 的分數其實接近「門檻函數」。** buyer 的兩個錨點常常只差 $2–27，再加上每個 phase 會被截在 [0, 30]，所以拿到的分數幾乎只有 0 和 30 兩種，取決於最好的 persona 是否追上 TA buyer 的中位數。
   - 在門檻附近，每多 $1 的平均 surplus 大約值 0.4–0.6 分。
   - **剩餘得分空間最大的就是 buyer：約 +20–25 分。**
4. **Best-of-three 會造成很大的向上偏誤。** 把 R045a 的三個 B0 複本（三個完全相同的 agent）當成三個 persona，照官方程式評分，最好的那個拿到 1.67，等於 Phase 2 滿分；但三個複本合起來的平均是 −1.0。單一市場或少量 rotation 的結果不能拿來當成績。
5. **Phase 3（20 分）和報告（20 分）目前都是 [Unknown]。** Phase 3 要看同學的分布，資料庫裡沒有。**使用者已確認（2026-12-12）手上沒有 Checkpoint 1／2 的官方 standings。** 因此在最終評分之前，正式 TA 的錨點和同學分布都沒有任何資料可以校正；這兩項會一直是 [Unknown]，只能靠 [Scenario] 處理。
6. **資源配置**：buyer 平均 surplus（L1 主線）的邊際價值遠高於其他方向。第二是報告（20 分、確定性高、只需要 CPU）。seller 的邊際價值低；而且沒有 checkpoint 資料，本地實驗量不到「正式 TA 比較強」這個主要風險，所以不建議再對 seller 投入 GPU。

---

## 1. Official Grading Specification

來源：`docs/2026-ADL-Final.md`（FAQ p.2–3、p.21–24、p.47、p.53–54）和 `adlmarket/report.py:200-306`、`adlmarket/config.py:430-448`、`adlmarket/setups.py:455-510`、`configs/economy.yaml`。

### 1.1 配分 [Official]

| 部分 | 配分 | 誰對誰 | 怎麼評 |
|---|---|---|---|
| Phase 1 | 30 | 學生 seller vs TA buyer | 你的 seller 放在 TA seller 的分數線上 |
| Phase 2 | 30 | TA seller vs 學生 buyer | 你的 buyer 放在 TA buyer 的分數線上 |
| Phase 3 | 20 | 學生 seller vs 學生 buyer | 和同學排名；第 1 名 20 分，最後一名 0 分，中間線性 |
| Report | 20 | — | ≤ 3 頁 PDF，12/22 截止 |

程式碼 12/20 截止（距今 8 天），報告 12/22 截止。

### 1.2 Raw score 和彙總 [Official]
- **Raw score**：seller 是每個市場的利潤（營收 − 售出單位的成本）；buyer 是每個市場的 surplus（買到的價值 − 付出的錢）。
- **結構**：每個 phase 有 3 個 economy。每個 economy 把全班隨機切成 5 seller × 10 buyer 的市場，每個市場跑 5 次 rotation（庫存移一個座位）。每個 persona agent 每個 phase 有 15 個 agent-market。
- **Economy**：E1 = 公開的 `items_example.json`，另外兩個 item 檔不公開。
- **評分流程**（`report.standings`）：
  1. **每個 economy 分開算錨點。** 把該 economy 裡被評角色的每個 TA persona，依它在各市場的平均 raw 排序。P10 對到 0.15，P80 對到 0.85。位置是 `floor(p/100 × (n−1))`。
     - **TA 有 3 個 persona 時（n = 3）：低錨點是最差的 TA，高錨點是第 2 名（中位數）的 TA。**
  2. **每個 economy 的 grade** = 通過兩個錨點的直線在你的平均 raw 上的值，**不截斷**。
  3. **agent grade** = 三個 economy 的 grade 平均。
  4. **學生 grade** = 三個 persona agent 中 grade 最高的那個。這是**事後取最大值**。
- **錨點 TA 怎麼上場**：`ta_anchors: true`。被評角色的 TA agent 會被**混進學生池子裡一起隨機分配**，所以錨點也只來自少數幾個市場，本身就有雜訊。
- **Phase 3**：`grading = None`，standings 依每位學生最好 persona 的平均 raw 排名，沒有 TA 錨點。
- **截斷**：程式算出的 phase 分數不截斷；期末成績才會把每個 phase 截在 [0, 配分] 內（FAQ p.2）。

### 1.3 規則中不清楚的地方 [Unknown]

| 項目 | 為什麼是 Unknown | 本報告的工作假設 |
|---|---|---|
| grade 怎麼換成 phase 分數 | FAQ 只說截在 [0, 30] | **Phase 分數 = 30 × clip(grade, 0, 1)**。需要向 TA 確認 |
| Phase 3 的 seller 和 buyer 排名怎麼合成 20 分 | 文件只寫「Both, ranked」 | 只在 [Scenario] 裡假設兩者平均 |
| 班級人數 N | 文件沒寫 | 不估 |
| 正式 TA 的 persona 數和分數分布 | 官方說公開 TA 不是正式 TA；正式 TA 包含「LLM and rule-based players」，數量可能不是 3 | 用公開 TA 當代理 |
| 兩個私有 economy 的物品結構 | 私有 | 只能假設和 E1 類似 |
| 報告的評分標準 | 只列了建議內容 | 只在 [Scenario] 裡處理 |

---

## 2. Available Evaluation Assets

| 資產 | 內容 | 是否可用於估分 | 用途 |
|---|---|---|---|
| `runs/R010` | Phase 1 設定；E1；rotate off；2 個市場；B0 seller p1 × 3 複本 + TA seller 7 席；buyer 全是 TA | ✅ | Seller 基準；seller 錨點 |
| `runs/R011` | Phase 2 設定；E1；rotate off；1 個市場；B0 buyer p1 × 3 + TA buyer 7 席 | ✅ | Buyer 基準；buyer 錨點 |
| `runs/R045a` | E1；seed 0；e0–e2（3 個 economy × 1 個市場）；rotate off；B0 buyer p1 × 3 + TA buyer 7 | ✅ | Buyer 基準；**唯一有 3 個 economy、能照官方逐 economy 評分的資料** |
| `runs/M1a_metrics(_v2)` | R010/R011 的彙整 | ✅（只用來交叉核對） | — |
| `runs/R080` | 以 R011 + R045a 做的 oracle audit | ✅（描述 buyer 損失組成） | 失敗機制 |
| `runs/R044`、`R044b`、`R046` | 離線單步生成診斷 | ❌ 沒有市場分數 | — |
| `runs/R081` | L1 訓練資料 | ❌ | — |
| `runs/R045_analysis` | **混有 R045b** | ⚠️ 只用 R045a 的列；本報告改從 R045a 的原始 `scores.json` 重算 | — |
| `tmp/r045_smoke` | mock 的 smoke test（LLM 被規則替代），**也含 R045b 目錄** | ❌ 不是真實 agent，而且受限 | — |
| **R045b** | P-AB 的市場資料，**L1 held-out** | ❌ **排除** | — |
| E2、E3、H1–H3 | 受保護的 economy | ❌ **排除**，沒有讀取 | — |
| Checkpoint 1／2 官方 standings | 不在 repo 裡；**使用者確認沒有這份資料**（2026-12-12） | ❌ 無法取得 | 原本是唯一能校正正式 TA 錨點和 Phase 3 位置的來源 |

**揭露**：盤點資料時，我讀了 `runs/R045_analysis/summary.md` 的前 1,500 字元，畫面上出現了 R045b e0 那一列的開頭幾個欄位。另外，`refine-logs/EXPERIMENT_TRACKER_20261207.md` 的 R045b 列本來就寫著它的 go/no-go 數字。**本報告沒有使用任何 R045b 的數字**；所有 buyer 數字都只來自 R011 和 R045a 的原始 `scores.json`。

**可用資料總量**：seller 有 30 個 agent-market（其中 B0 只有 3 個）；buyer 有 60 個 agent-market（其中 B0 有 12 個）。**全部都來自 E1、rotate off、只用 persona p1。**

---

## 3. Current Seller Benchmark

### 3.1 分數 [Proxy]

| 來源 | agent | n（市場） | raw $ | 平均 |
|---|---|---|---|---|
| R010 | B0 seller p1 r1 / r2 / r3 | 1 / 1 / 1 | 239.6 / 193.1 / 288.4 | **240.3** |
| R010 | TA seller p3 / p2 / p1 | 2 / 2 / 3 | −61.0 / 121.4 / 228.7 | — |
| R045a（buyer 實驗的背景 seller） | TA seller p3 / p2 / p1 | 5 / 4 / 6 | 37.6 / 207.7 / 222.7 | — |

| 錨點來源 | 低錨點（→ 0.15） | 高錨點（→ 0.85） | 間距 | B0 代理 grade |
|---|---|---|---|---|
| R010（Phase 1 設定） | −61.0（p3） | 121.4（p2） | $182.4 | 1.13 / 1.30 / 1.49；複本平均 **1.31** |
| R045a 的 TA seller（敏感度檢查，對手不同） | 37.6（p3） | 207.7（p2） | $170.1 | 以 $240.3 計 → **0.98** |

- **Normalized**（利潤 ÷ 把所有庫存以最高首單位價值賣出的理論上限）：B0 是 0.323，TA 是 0.194（最高 0.466）。B0 seller 確實比公開 TA seller 好，但離理論上限還很遠。
- **失敗行為**：R010 B0 seller 只有 F2（浪費回合）1/3；格式失敗是 0（BASELINE_REPORT §2）。

### 3.2 不確定性
- 同一個 agent 在不同市場之間的 SD（pooled，dof = 18）：**$124.5**。其中包含座位效應，因為 rotate off 時每個座位拿到的庫存組合不同。
  - 例如 R010 的 e0_m1，同一個市場裡 seller 的分數從 −$176 到 $325。
- B0 的平均 $240.3 是 3 個各只跑 1 個市場的複本。SE ≈ 124.5/√3 ≈ $72；95% 區間約 **[$99, $381]**。
  - 區間下界 $99 用 R010 錨點換算是 grade 0.76，大約 23 分。
- **Cross-persona [Unknown]**：只測過 p1（fair seller）。p2（tough）和 p3（sell everything）完全沒有測過。

---

## 4. Current Buyer Benchmark

### 4.1 分數 [Proxy]

| 來源 | agent | 各市場 raw $ | 平均 |
|---|---|---|---|
| R011 | B0 buyer p1 r1 / r2 / r3 | −24.5 / 80.3 / −146.6 | **−30.3** |
| R011 | TA buyer p2 / p1 / p3 | — | 107.4 / 122.1 / 138.2 |
| R045a | B0 r1（e0 / e1 / e2） | 88.8 / 4.0 / −31.5 | 20.4 |
| R045a | B0 r2 | 107.5 / 130.2 / 62.8 | 100.2 |
| R045a | B0 r3 | 182.8 / 281.9 / −25.9 | 146.3 |
| R045a | B0 合併（9 個 agent-market） | — | **89.0** |
| R045a | TA buyer p1 / p3 / p2 | — | 140.9 / 156.5 / 158.0 |

| 比較 | B0 平均 − TA 中位數 |
|---|---|
| R011 | −30.3 − 122.1 = **−$152** |
| R045a | 89.0 − 156.5 = **−$67.5** |

### 4.2 照官方程式逐 economy 評分（R045a）[Proxy]

| economy | TA 平均（p1 / p2 / p3） | 低錨點 | 高錨點 | 間距 | B0 r1 / r2 / r3 的 grade |
|---|---|---|---|---|---|
| e0 | 163.3 / 189.7 / 172.3 | 163.3 | 172.3 | **$9.0** | −5.63 / −4.18 / 1.67 |
| e1 | 174.0 / 138.9 / 165.5 | 138.9 | 165.5 | $26.6 | −3.40 / −0.08 / 3.92 |
| e2 | 57.8 / 145.5 / 140.0 | 57.8 | 140.0 | $82.1 | −0.61 / 0.19 / −0.56 |
| **三個 economy 平均** | | | | | **−3.22 / −1.35 / 1.67** |

- 如果把三個完全相同的 B0 複本當成三個 persona，照官方「取最好的一個」，會得到 **1.67，也就是 Phase 2 滿分**。但三個複本合起來的平均是 −0.97。
- 這是 best-of-three 偏誤加上錨點雜訊的直接證據。這裡每個 economy 只有 1 個市場、沒有 rotation，所以偏誤被放大；正式評分有 5 次 rotation，偏誤會小一些，見 §5。

### 4.3 其他觀察
- **Normalized**（surplus ÷ 以成本價買最佳組合的上限，上限中位數 $422）：B0 是 0.140，TA 是 0.379（最高 0.631）。
- **主要損失**：重複購買造成的浪費現金（R080 A2：合計 $2,104，和 surplus 的 ρ = −0.61），還有 F4 重複購買／超過需求 3/3（BASELINE_REPORT）。
- 同一個 agent 在不同市場之間的 SD（pooled，dof = 45）：**$56.5**；全部資料的 SD 是 $76.8。
- **Cross-persona [Unknown]**：只測過 p1（careful）。p2（bargain hunter）和 p3（quick buyer）沒有測過。

---

## 5. Local Grade Proxy

### 5.1 方法
1. 用 Monte Carlo 重現官方流程：3 個 economy × 每個 economy 5 個市場（rotation 平均）。錨點和學生都加上市場雜訊，逐 economy 計算錨點和 grade，取三個 persona 中最好的，再換成 `30 × clip(grade, 0, 1)`。
2. TA 的真實平均：buyer 用 R045a 的合併值（140.9 / 156.5 / 158.0）；seller 用 R010 和 R045a 的平均（−12.0 / 164.5 / 225.7）。
3. 市場雜訊用 §3.2、§4.3 的 pooled within-agent SD。buyer 另外用 SD $90 做敏感度檢查。
4. 每個設定跑 6,000 次。
5. **限制**：模型假設正式 TA 等於公開 TA，而且三個 persona 的能力相同。座位效應和同場其他學生的影響都只用雜訊近似。

### 5.2 Phase 分數和平均 raw 的關係 [Proxy]

**Buyer**（TA 中位數 $156.5）

| 平均 surplus | 只有一個 persona（SD 56.5） | best-of-3（SD 56.5） | best-of-3（SD 90） |
|---|---|---|---|
| $76（中位數 − 80） | 0.1 | 0.2 | 3.8 |
| **$96（中位數 − 60，約等於 B0）** | 0.6 | **1.8** | **9.0** |
| $116（中位數 − 40） | 3.9 | 8.8 | 16.4 |
| $136（中位數 − 20） | 12.6 | 20.8 | 24.0 |
| $156（中位數） | 22.3 | 28.4 | 28.1 |
| $176（中位數 + 20） | 28.2 | 29.9 | 29.6 |

**Seller**（TA 中位數 $164.5，SD 124.5）

| 平均利潤 | 只有一個 persona | best-of-3 |
|---|---|---|
| $64 | 13.6 | 18.2 |
| $104 | 19.5 | 23.7 |
| $164 | 26.5 | 28.7 |
| **$224–264（B0 在這一帶）** | 29.4–29.9 | **29.9–30.0** |

### 5.3 代理成績

| 角色 | 目前平均 | Phase 分數（代理，/30） | 範圍的依據 |
|---|---|---|---|
| Seller（B0 p1） | $240 | **約 30**；B0 平均取 95% 下界 $99 時約 23 | §5.2 seller 表 |
| Buyer（B0 p1） | $89（R045a）；−$30（R011） | **約 1–6**；以 R011 的相對差距 −$152 計算則是 0 | §5.2 buyer 表 |

- **Best-of-three 偏誤的大小**：把「只有一個 persona」和「best-of-3」兩欄相減。
  - buyer 在中位數 − 20 附近是 **+8 分**。
  - seller 在中位數 − 100 附近是 **+4.6 分**。
- 所以任何單一 persona 的估計都必須依這個表校正，不能直接當成學生成績。

---

## 6. Grade Sensitivity Analysis

### 6.1 名目斜率（錨點固定時）[Proxy]

1 分 = 30 分裡的 1 分 = grade 0.0333。所需美元 = 錨點間距 ÷ 21。

| 角色 | 錨點間距 | 1 分需要的 $ |
|---|---|---|
| Seller（R010 / R045a） | $182 / $170 | **$8.7 / $8.1** |
| Buyer（R045a 合併 / e0 / e1 / e2） | $15.6 / $9.0 / $26.6 / $82.1 | **$0.74** / 0.43 / 1.27 / 3.9 |
| Buyer（R011） | $14.8 | $0.70 |
| TA buyer 作為 R010 的對手 | $2.2 | $0.10 |

### 6.2 考慮雜訊和截斷之後的有效斜率 [Proxy]
- **Buyer**：
  - 在中位數 − 60 到 − 40 之間，約 0.35 分/$。
  - 在中位數 − 40 到 − 20 之間，約 **0.6 分/$**。
  - 超過中位數之後，接近 0。
- **Seller**：
  - 在中位數附近，約 0.07 分/$。
  - B0 所在的位置（中位數 + 75）接近 0，已經飽和。

### 6.3 Seat、rotation 和 economy 的效應
- **Seller 的座位效應很大。** rotate off 時，同一個市場裡 seller 的分數可以差 $500（R010 e0_m1）。正式評分的 5 次 rotation 會消掉市場內部的座位差異，但消不掉不同市場之間組成的差異。B0 seller 的 3 個點都是 rotate off 的單一座位，所以 seat 和 agent 的效果混在一起。
- **Buyer 的座位效應比較小。** 同一個 economy 裡每個 buyer 的價值表和預算都一樣，差異主要來自互動順序和對手。
- **Economy 之間的差異很大。** R045a 三個 economy 的 TA buyer 錨點間距從 $9 到 $82。grade 是先逐 economy 算、再平均，**而且每個 economy 的 grade 都不截斷**。所以只要有一個 economy 的錨點間距很小，就可能產生 ±5 這種極端值，主導三個 economy 的平均。
- **跨 economy 的泛化 [Unknown]**：所有資料都只有 E1；兩個私有 economy 沒有資料，E2 和 E3 受保護、不能用。

---

## 7. Final Grade Scenario Analysis [Scenario]

每個數字都寫明假設。**這些不是預測正式成績。**

| 部分 | Conservative | Base | Optimistic | 假設 |
|---|---|---|---|---|
| Phase 1 seller /30 | 16.5 | 28 | 30 | C：正式 TA seller 比公開 TA 強，B0 只落在正式 TA 的中位數（grade ≈ 0.55）。B：正式 TA ≈ 公開 TA，再扣掉 B0 的不確定性（95% 下界約 23 分）。O：§5.3 的點估計 |
| Phase 2 buyer /30（buyer 維持 B0） | 0 | 2 | 9 | C：R011 的相對差距 −$152。B：R045a 的 −$67、SD 56.5。O：同樣差距、SD 90，加上 best-of-3 |
| Phase 3 /20 | 5 | 8 | 13 | **[Unknown]**；只假設 20 × 平均（seller 百分位，buyer 百分位）。C = (0.5, 0)，B = (0.6, 0.2)，O = (0.8, 0.5)。這些百分位沒有任何資料根據 |
| Report /20 | 12 | 15 | 18 | **[Unknown]**；假設拿到 60% / 75% / 90% |
| **合計 /100** | **33.5** | **53** | **70** | |
| 其中有代理證據的部分（P1 + P2） | 16.5 | 30 | 39 | |

**條件情境：buyer 改善成功**（例如 L1 讓 buyer 平均追上 TA 中位數 ± $20）：

| buyer 平均 | Phase 2 |
|---|---|
| 中位數 − 20 | 約 21 |
| 中位數 | 約 28 |

也就是比 Base 多 **+19 到 +26 分**，而且 Phase 3 的 buyer 排名也可能跟著上升 [Unknown]。

**Phase 3 的排名敏感度**：Phase 3 分數 = 20 × (N − rank) / (N − 1)，所以每往上一名值 20 / (N − 1) 分。N 是 [Unknown]；例如 N = 60 時，一名約 0.34 分。在不知道同學分布的情況下，無法把美元換算成名次。

---

## 8. Uncertainty and Limitations

1. **正式 TA ≠ 公開 TA。** 這是最大的偏誤來源，方向未知。Seller 的 Conservative 和 Base 差了 11.5 分，主要就來自這一點。
2. **樣本極少。** B0 seller 只有 3 個 agent-market；B0 buyer 只有 12 個。全部只有 E1、rotate off、persona p1。
3. **Best-of-three 是事後取最大值。** 單一 persona 會低估學生分數；看到最好的 persona 結果之後再拿它的分數當估計，則會高估。§5.2 兩欄的差就是偏誤的量級。
4. **錨點本身有雜訊。** 錨點只由 3 個 TA persona、每個 economy 一個市場決定，buyer 的錨點間距可以小到 $2–9。
5. **同場干擾。** 正式 Phase 1／2 的同場對手是其他同學的 agent，不是 TA 填位。例如同學的 buyer 重複購買，會把現金轉給 seller（R011 的 TA seller 錨點因此偏高，BASELINE_REPORT §4）。這一點無法從現有資料估計。
6. **grade 換成分數的方式、Phase 3 怎麼合成、班級人數、報告怎麼評**：全部是 [Unknown]（§1.3）。
7. **蒙地卡羅的假設**：常態雜訊、三個 persona 能力相同、TA 的真實平均等於觀察到的平均。
8. **沒有統計推論的部分**：Phase 3 和報告分數完全是情境估計，不能當成證據。

---

## 9. Research Resource Allocation Recommendations

### 9.1 各方向的預期邊際得分

| 方向 | 影響的部分 | 預期邊際分數 | 證據強度 | 成本 | 建議 |
|---|---|---|---|---|---|
| **A. 提高 buyer 平均 surplus**（L1 主線；處理重複購買） | P2、P3 | 平均 surplus 從中位數 − 67 提高到 − 40：約 +5–7；提高到 − 20：約 +18；追上中位數：約 +25 | 機制有證據（R080：浪費現金是主要損失）；L1 的效果還不知道 | GPU，已在進行 | **最高優先，維持現行主線，不要干擾** |
| **B. 用好 buyer 的三個 persona 名額** | P2、P3 | 以 p1 = $89 為例：p2、p3 若有 $120，約 +7.5；若有 $150，約 +23。平均低於門檻時，提高分數的變異也有幫助（SD 56.5 → 90：+7） | 只靠模擬；p2、p3 從來沒測過 | 寫 persona 0 GPU；驗證需要 GPU | 次高。三個名額裡**至少放兩種不同的策略**；因為成績取最大值，多放一個不同策略最多讓它沒用，不會拉低最好那個的分數（假設各 persona 被分到不同市場、不互相影響） |
| **C. 報告** | Report | 0–20 分；和市場雜訊無關 | 確定性高 | CPU 和寫作時間 | 高優先；在 12/20–12/22 之間預留時間 |
| **D. Seller 的穩健性** | P1、P3 | 若正式 TA ≈ 公開 TA，≤ 2 分；若正式 TA 更強，最多可以保住約 11–13 分 | 方向未知 | 一個驗證 run 約 4 GPU-h | 低。沒有 checkpoint 資料，任何本地 run 都只能用公開 TA 當對手，**量不到「正式 TA 比較強」這個風險**；rotate on 驗證只能縮小我們自己這邊的不確定性（persona、座位），對 Conservative 情境沒有幫助 |
| E. ~~拿官方 checkpoint standings~~ | — | — | — | — | **不可行**（使用者確認沒有這份資料） |
| **E′. 向 TA 確認規則** | P1–P3 | 不直接加分；但「grade 怎麼換成分數」會直接改變 §5–§7 的每個數字 | — | 0 GPU | 仍建議做（需要使用者） |
| F. 只是增加量測精度 | — | 0（不直接加分） | — | 高 | 只在要做取捨決策時才做 |

### 9.2 要可靠估分所需的最少額外資料或實驗（**都沒有執行**）

1. ~~（0 GPU）Checkpoint 1／2 的官方 standings 和 grade。~~ **使用者確認沒有這份資料（2026-12-12）。**
   - 後果：正式 TA 錨點和同學分布在最終評分前都無法校正。**沒有任何本地實驗能補上這個缺口**，因為本地只能用公開 TA。
   - 所以 seller 的 Conservative／Base 差距（約 11.5 分）和 Phase 3 的全部分數，都只能維持 [Scenario]。
2. **（0 GPU）向 TA 確認兩件事**：(a) grade 怎麼換成 phase 分數；(b) Phase 3 的 seller 和 buyer 排名怎麼合成 20 分。
3. **（約 4 GPU-h）Buyer 最終候選的 p1–p3 驗證。**
   - 設定：E1、Phase 2 設定、rotate on、1 個市場 × 5 次 rotation，席位為 3 persona + 3 TA 錨點 + 4 TA 填位。
   - 每個 persona 有 5 個 agent-market，SE 約 $25。這足以分辨「差距 −$67」和「差距 0」，但分不出 ±$10。
   - 要把 SE 降到 $10，每個 persona 需要約 32 個 agent-market（約 13 GPU-h），**不建議**。
   - 依 AGENTS #13，實際提出時要另外寫 gate 計畫。
4. **（約 4 GPU-h）Seller p1–p3 的 rotate on 驗證**：設定同上。只有在第 1 項顯示正式 TA seller 明顯比公開 TA 強時才值得跑。

---

## 10. Proposed Grade Estimation Tool（只有設計，沒有實作）

- **目的**：輸入任意 run 的 `scores.json`，輸出 [Proxy] 成績、best-of-3 校正後的期望 phase 分數，以及不確定性。
- **輸入**：
  - run 清單和排除清單：預設排除 R045b 和任何 `allow_holdout` 的 run。
  - 角色。
  - TA 錨點來源：預設是同一個 run 的公開 TA；保留「使用者給定錨點」的介面，以便最終成績公布後回頭校正。
- **核心**：
  1. **直接呼叫 `adlmarket.report.standings`**，不重寫，確保和正式程式一致。
  2. 用 bootstrap（以市場為單位重抽）和 Monte Carlo（本報告 §5.1 的方法）算出 E[30 × clip(grade, 0, 1)]，以及 P10 和 P90。
  3. 輸出「只有一個 persona」和「best-of-3」兩欄，並標出偏誤。
- **輸出**：每個角色一張表，欄位包含 raw、anchor、名目 grade、期望分數、可信等級、資料缺口；每個數字都標上 [Official]／[Proxy]／[Scenario]／[Unknown]。
- **防呆**：
  - 拒絕讀取已登記為 held-out 的 run 或 economy。
  - 單一市場或單一 economy 的結果只輸出描述，不輸出成績。
  - 每次輸出都附上「公開 TA ≠ 正式 TA」的警告。
- **不做的事**：不跑市場；不做模型選擇（避免反覆用同一批資料挑模型）。

---

## 總表

| 角色 | 目前表現（E1，p1） | 代理成績 | 可信程度 | 剩餘得分空間 | 最值得投入的方向 |
|---|---|---|---|---|---|
| Seller（P1，30） | $240/市場；公開 TA 是 −61 / 121 / 229 | grade 1.13–1.49 → **約 28–30 分**（下界約 23） | **低到中**：n = 3、rotate off、正式 TA 不知道 | 若正式 TA ≈ 公開 TA：0–2 分；若正式 TA 更強：最多約 13 分 | 沒有校正資料；不建議再投入，只維持現狀 |
| Buyer（P2，30） | $89（R045a）／−$30（R011）；TA 中位數 $122–157 | **約 1–6 分**（Base 2） | **中**：方向一致（兩個來源都遠低於 TA），但量級不確定 | **+20–25 分**（最大） | L1 主線處理重複購買；三個 persona 名額用不同策略 |
| Seller p2／p3、Buyer p2／p3 | 從未測量 | **Unknown** | — | 透過 best-of-3 提高期望值 | 0 GPU 先設計，必要時用一個 4 GPU-h 的 run 驗證 |
| Phase 3（20） | 沒有同學資料 | **Unknown**（情境 5–13） | 無 | 0–15 | 無法校正（沒有 checkpoint 資料）；唯一可行的是提高絕對表現，buyer 改善會連帶提高名次 |
| Report（20） | — | **Unknown**（情境 12–18） | 無 | 2–8 | 在 12/20–22 預留撰寫時間 |
| **合計** | | **Scenario：33.5 / 53 / 70**；buyer 成功時 Base 約 72–79 | 低 | | **Buyer > Report > 向 TA 確認規則 > Seller** |
