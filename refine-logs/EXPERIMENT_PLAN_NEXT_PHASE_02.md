# Experiment Plan：Next Phase 02（seller persona 組合的確認、buyer 的缺口診斷）

狀態：**使用者 2026-12-21 核准：seller 改用三種 list 倍數的組合（SP-D、SP-E 照 §1.2 凍結）、R101（上限 5.5 GPU-h）、buyer 缺口診斷（CPU）開始。R102 與 §5 尚未決定。** 尚未執行 GPU。
- 前置：`NP-SELLER2: 5.5` 要由使用者寫入實驗室機的 `lab_caps.yaml`。
- 依據：[EXPERIMENT_PLAN_NEXT_PHASE_01.md](EXPERIMENT_PLAN_NEXT_PHASE_01.md) §7.1（R095、R096 的結果）、[NEXT_PHASE_RESEARCH_BRIEF_01.md](NEXT_PHASE_RESEARCH_BRIEF_01.md)。
- 沿用的限制：不讀 `runs/R045b`、`runs/R045_analysis/`；E2、E3、H1–H3 不用；E4–E6 只評估；E7 只當訓練資料；R086 不用來挑模型；不改 `adlmarket/`；`lab_caps.yaml` 只有使用者能改。

---

## 0. 總覽

R096 之後的狀況：base model 加 persona 的 seller 已經明顯優於 B0，所以這一輪不訓練 seller LoRA。要回答的是「提交哪三個 seller persona」和「buyer 剩下的缺口能不能回收」。

| 順序 | Run | 內容 | 機器 | GPU-h [估] | 分段 gate |
|---|---|---|---|---|---|
| 1 | — | Buyer 缺口診斷（R095 的軌跡） | 本機 CPU | 0 | — |
| 2 | R101 | Seller persona 組合在沒看過的 economy（E6） | 實驗室 WSL | 4.8–5.0 | 有（先跑 rotation 0） |
| 3 | R102 | Seller 候選組合在有 TA seller 的 Phase 1 市場（E1） | 實驗室 WSL | 2–4，待 dry-run 確認市場數 | 視市場數而定 |
| — | 擱置 | R097–R100（seller LoRA 蒸餾） | — | — | — |

額度：使用者給的計畫用上限約 20 GPU-h，已用 5.63（NP-CAL 1.152、NP-SELLER 4.477），剩約 14.4。本計畫最多用約 9。

**建議的里程碑（由使用者寫入實驗室機的 `lab_caps.yaml`）**：`NP-SELLER2: 5.5`（R101）、`NP-SELLER3: 4.5`（R102，dry-run 後可能下修）。

---

## 1. Seller：為什麼改用「list 倍數」的組合

### 1.1 依據

| 證據 | 內容 |
|---|---|
| R096 [已驗證] | S-C（不用價格表，1.5 × list 起跳、沒賣降 10%）$495，高於 S-A（E1 表 0.79）$407；S-C 的目標價符合率 0.80 也最高 |
| 規格 [已驗證] | buyer 價值 = list × U(1.2, 2.0)，所以 1.15 × list 在任何 economy 都不會高於價值；1.5 × list 約有四成商品起價高於價值，靠降價修正 |
| 計畫 01 §2.3 [已驗證] | E1 價格表在 E4–E7 會誤用 1–7 種商品；list 倍數沒有這個問題 |
| CPU 腳本模擬 [已驗證，僅限腳本對手] | 見下表 |

CPU 模擬（E1，每格 20 個市場，括號內是標準誤；`tmp/next_phase/sim/sim_results_md.json`）：

| 受測 seller | A 貪婪 buyer | B 議價型（門檻 0.8）、對手掛 list | C 議價型、對手是內建議價 seller | D 各半 | E 議價型、對手也漲價 |
|---|---|---|---|---|---|
| 類 B0 | 278 (15) | 214 (15) | 307 (18) | 318 (16) | 268 (16) |
| 1.5 × list ＋ 降 10% | 377 (33) | 286 (32) | 260 (37) | 516 (35) | 395 (34) |
| 1.3 × list ＋ 降 10% | 327 (27) | 266 (26) | 299 (26) | 437 (26) | 323 (25) |
| 1.15 × list ＋ 降 10% | 320 (22) | 260 (20) | 291 (17) | 395 (21) | 304 (19) |

- 三種倍數在 5 種情境中有 4 種高於類 B0；情境 C（門檻嚴格的 buyer、對手更貴）三種都略低（260–299 對 307）。
- 起價越高，平均越高、變異也越大；1.15 最穩。這正好適合「三個 persona 取最好」的規則。

### 1.2 候選組合（**草稿，尚未凍結**）

| 代號 | 規則 | 角色 |
|---|---|---|
| SP-C（已凍結 `np_sp_c2`） | 1.5 × list 起跳，一個 round 沒賣降 10%，不低於 1.1 × 成本 | 積極 |
| SP-D（新） | 同上，起跳 1.3 × list | 中間 |
| SP-E（新） | 同上，起跳 1.15 × list | 保守：任何 economy 起價都不高於價值 |

- SP-D、SP-E 的文字和 `np_sp_c2` 只差第 1 條的倍數；由產生器產出並寫成測試。
- S-A（E1 表）保留在 R101 當對照，用來量價格表在別的 economy 的實際誤用，不列入提交候選。
- 提交時 seller 的 LoRA 仍是未訓練的（和現在的 B0 相同），只換三個 persona。

---

## 2. R101：seller persona 組合在沒看過的 economy（E6）

### 2.1 Hypothesis

- H1（行為）：SP-C、SP-D、SP-E 在 E6（價值與成本都和 E1 不同）仍然照規則訂價與降價，no_call、X1、X2 不比 S-B0 差。
- H2（描述）：三者的每單位利潤高於 S-B0。只描述，不檢定。
- H3（描述）：S-A 在 E6 會有少數商品套用 E1 的價格（計畫 01 §2.3 用程式算的是 5 種同編號同成本、其中 1 種高於當地價值）。

### 2.2 Baseline 與 Variables

- 席位（全部 identity LoRA、thinking off）：S-B0（官方 `persona_1`）、SP-C、SP-D、SP-E、S-A。
- 設定同 R096，只換 item 檔為 `scenarios/generated/items_E6.json`（E6 只用於評估）：Phase 1、10 個公開 TA buyer、`ta_anchors: false`、`rotate: true`、seed 0。
- Variable：seller 席位的 persona。固定：LoRA、解碼、對手。

### 2.3 Metrics

沿用 R096 的全部定義（`adlresearch.sellermarket`）：no_call、X1、X2、M1、M2；利潤、售出單位、每單位利潤、拿走的利得比例、上架 tick、目標價符合率、依 rotation 配對的差（都只描述）。另外對 S-A 回報「套用 E1 表價格的商品數，以及其中高於 E6 價值的數量」。

### 2.4 分段 gate：**有**

理由：預估 4.8–5.0 GPU-h（R096 實測每場約 0.9–1.0 小時）；rotation 0 的資料之後照常使用；有便宜的機制指標。

| 項目 | 內容（看任何結果之前登記） |
|---|---|
| 先跑 | rotation 0（約 1.0 GPU-h） |
| 比較對象 | 同場的 S-B0 |
| 門檻（沿用） | no_call ≤ 20%；X1、X2 的（受測 − S-B0）≤ +2 個百分點 |
| GO | SP-C、SP-D、SP-E 至少一個通過 → `--resume` |
| NO-GO | 三個都不通過 → 停，回報 |
| INVALID | 工程問題 → 修好重跑 |

GO 不代表有效，NO-GO 不代表無效。這是探索性 pilot，沒有「看起來有效就提早停」的規則。

### 2.5 Success Criteria

- 工程：5 個市場完成、每個席位 5 組不同庫存、persona hash 驗證、基礎設施失敗 < 1%。
- 研究：只描述。不宣稱利潤效果。
- 結果的用途（由使用者決定）：三個 list 倍數 persona 在 E1（R096 只有 SP-C）與 E6 都沒有安全問題，就列為提交候選。

### 2.6 Compute Budget

5 個市場 × 0.95–1.0 = 4.8–5.0 GPU-h；設定檔宣告 5.5；里程碑 `NP-SELLER2: 5.5`。

### 2.7 限制

- 對手仍是公開 TA buyer；它回答不了「正式 TA buyer 的價格門檻」。這個風險只能靠三種價格水準對沖。
- SP-D、SP-E 在 E1 沒有市場資料（R096 沒有這兩個席位）。

---

## 3. R102：候選組合在有 TA seller 的 Phase 1 市場（E1）

- 目的：R096 與 R101 同場都沒有 TA seller，所以沒有 grade。R102 讓候選 persona 和公開 TA seller 同場，得到官方評分線上的 grade（仍是公開 TA，不是正式成績）。
- 設計：受測席位 SP-C、SP-D、SP-E，`ta_anchors` 用引擎預設（加 3 個 TA seller），E1、Phase 1。
- **待確認**：引擎會把 seller 分成幾個市場、要不要補一個 B0 席位才能湊成每場 5 個 seller。ticket 的第一步是 dry-run 算出市場數與時數；超過約 4 GPU-h 就先回報，不啟動。
- 分段 gate：dry-run 後若超過 2 GPU-h 則有（同 §2.4）；否則無。
- 只描述。排在 R101 之後，是否執行由使用者看 R101 的結果決定。

---

## 4. Buyer：缺口診斷（CPU，0 GPU）

### 4.1 背景

R095：R093 在 E1 平均 $204.8，24 種只買到 17.2 種；「看板上有卻沒買到」平均 $135，是最大的一塊。滿分線是 $229，Phase 3 前 10 名是 $182 以上。

### 4.2 要回答的問題（用 R095a／b 的軌跡，不讀 R045b）

1. 30 個回合怎麼用掉：成功購買、搶購落空、wait、其他，各幾個回合。
2. 沒買到的那 7 種：是 seller 太晚上架（公開 TA seller 平均第 6–14 回合才上架）、搶輸、還是回合用完。
3. 每次搶購落空時，當下第二好的選擇淨值差多少；如果改買「比較少人搶」的商品，事後看能多拿多少（沿用診斷的事後指派上界與靜態貪婪上界）。
4. 開場看板是空的那幾個回合做了什麼。

### 4.3 產出與下一步

- 產出：一份診斷（放 `refine-logs/`）與可重現的腳本（進版控，不放 `tmp/`）。
- 事前登記的判讀：可回收金額的上界若低於約 $25（L1 多次量到的市場雜訊量級），buyer 維持 R093；否則提出具體的修改（persona 規則或重新標籤），另寫計畫，由使用者決定。
- 這一步不動 buyer 的 persona、不訓練。

---

## 5. 擱置：seller LoRA 蒸餾（R097–R100）

理由：它是為「base model 不照 persona 做」準備的；R096 顯示 base model 做得到（S-C 的 rotation 0 逐回合完全照規則）。保留 ticket 05、06 為 `needs-triage`；只有在 R101 顯示換 economy 後 persona 執行明顯變差時才重新提出。

---

## 6. 預期加分範圍（情境估計，不是預測）

| 項目 | 現在提交的 | 做完這一輪後（估計） | 依據與主要不確定 |
|---|---|---|---|
| Phase 1 | 21.7 | 30 | R096 本機增幅 $128–$216，滿分只需再多 $78；正式 TA buyer 的門檻未知 |
| Phase 2 | 9.3 | 約 26（22–28） | R095 的 $204.8 代入換算公式；E1 是訓練來源 |
| Phase 3 | 1.7 | 約 13–16 | 假設同學維持 Checkpoint 2 的水準（偏樂觀） |
| 合計（80） | 32.7 | 約 65–74 | 第 1 名 78.8；要到前 10 名還需要 buyer 的增益 |

這一輪本身不會再提高估計值；它的作用是把 seller 這 +16 分左右的估計，從「一個 economy、一個 persona」變成「兩個 economy、三個價格水準」。

---

## 7. 請使用者決定

1. Seller 的提交組合改用三種 list 倍數（1.5／1.3／1.15）是否同意；SP-D、SP-E 的文字核准後才凍結。
2. 是否核准 R101（上限 5.5 GPU-h）。
3. R102 是否要做；或把額度留給 buyer。
4. Buyer 缺口診斷（CPU）是否現在開始。
5. Seller LoRA 蒸餾擱置是否同意。
