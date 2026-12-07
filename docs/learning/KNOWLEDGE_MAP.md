# Knowledge Map — ADL 2026 Final 技術學習路線

建立日期：2026-12-07　依據：`docs/research/PROBLEM_ANALYSIS.md`、`RESEARCH_MAP.md`、`TECHNIQUE_CATALOG.md`
性質：**學習用文件**，不是研究結論。技術是否採用，由實驗與使用者決定。

學習目標（每項技術都要能回答這 5 題）：
1. 它怎麼運作？ 2. 解決什麼模型問題？ 3. 和其他技術差在哪、取捨是什麼？
4. 什麼情況該用／不該用？ 5. 用什麼實驗證明它有效？

---

## 1. 骨幹：所有技術都建立在同一組概念上

本專案每一項訓練技術，都可以用兩個問題來區分：

- **學誰的軌跡？**（官方資料／規則策略／TA／模型自己／強模型）
- **用什麼訊號決定學多少？**（全部照抄／只學好的／好壞比較／依獎勵加減權重）

所以第一個核心概念是「policy、trajectory、reward」。之後每學一項技術，都把它放回這張表裡。

## 2. 依賴關係

```mermaid
graph TD
  C1[C1 Policy・Trajectory・Reward] --> C2[C2 Tool calling 與 chat template]
  C1 --> C3[C3 SFT／行為複製]
  C2 --> C3
  C3 --> C4[C4 LoRA 機制]
  C3 --> C5[C5 分布落差與資料重整]
  C1 --> C6[C6 失敗行為分析／Error taxonomy]
  C2 --> C6
  C6 --> C7[C7 評估：錨點分數・變異・Dev/Held-out]
  C1 --> C7

  C3 --> A1[A1 規則專家蒸餾]
  C3 --> A2[A2 負樣本]
  C3 --> A3[A3 Reward-filtered SFT／ReST-EM]
  C7 --> A3
  A3 --> A4[A4 偏好學習 DPO/KTO]
  A3 --> A5[A5 RL／GRPO]
  C1 --> A6[A6 In-context 回饋／自博弈]
  C3 --> A7[A7 強模型蒸餾]
```

## 3. 第一輪 Baseline 需要的核心概念（深入學，依序）

| # | 概念 | 為什麼 baseline 需要它 | 先備 | 對應文件 |
|---|---|---|---|---|
| C1 | Policy・Trajectory・Reward | 所有技術的共同語言；看懂官方資料每一列是什麼 | 已知：persona、市場運作（lesson 0001–0002） | Catalog 全篇 |
| C2 | Tool calling 與 chat template | 模型「動作」的實體形式；格式錯 = 該 turn 作廢 | C1 | PA §4、T2.1 |
| C3 | SFT／行為複製 | Baseline 的訓練方法；要知道它學到的是「模仿」而不是「最佳化」 | C1、C2 | T3.1、P5、P8 |
| C4 | LoRA 機制（rank、alpha、target modules） | 作業硬限制 rank ≤ 32、僅 LM 層；理解容量與成本 | C3 | PA §1.1 |
| C5 | 分布落差與資料重整 | 官方資料與現行環境不一致（12 vs 24 商品、預算、價值結構） | C3 | PA §6、T4.1 |
| C6 | 失敗行為分析（error taxonomy） | AGENTS.md #2：先分析失敗才選方法；pilot 的核心產出 | C1、C2 | T1.1、T5.1、P3 |
| C7 | 評估設計：錨點分數、變異、Dev/Held-out | 判斷 baseline 是否真的變好，而不是運氣 | C1、C6 | PA §1.2、D4、T5.2 |

建議順序：C1 → C2 → C6 → C3 → C4 → C5 → C7
（C6 提前：因為 baseline 的第一步是 pilot 看 base model 失敗在哪，再決定訓練資料。）

## 4. 進階技術（只建立初步認知）

| # | 技術 | 一句話直覺 | 學誰的軌跡／什麼訊號 | 目前狀態 |
|---|---|---|---|---|
| A1 | 規則專家蒸餾 | 用腳本策略打市場，讓 LoRA 模仿它的決策 | 規則策略／全部照抄 | 需先測規則策略的分數 |
| A2 | 負樣本 | 讓模型看到「錯的 tool call」並學會修正 | 構造的錯誤樣本／對照 | P6，類比證據 |
| A3 | Reward-filtered SFT（ReST-EM） | 自己玩、只留高分的、再模仿 | 模型自己／只學好的 | ⚠ 獎勵噪聲大 |
| A4 | 偏好學習 DPO／KTO | 給「好 vs 壞」成對樣本，學偏好方向 | 任意來源／好壞比較 | ⚠ 尚無文獻 |
| A5 | RL／GRPO | 線上取樣，依獎勵推高好動作的機率 | 模型自己／依獎勵加減 | ⚠ 成本很高、證據偏負 |
| A6 | In-context 回饋／自博弈 | 不改權重，把 critic 回饋放進 context | 推論時 | 作業無法外掛，只能產資料 |
| A7 | 強模型蒸餾 | 讓 GPT-4 級模型示範 | 強模型／全部照抄 | 需付費，D4 未同意 |

⚠ = AGENTS.md #3：啟動前需先完整解釋並確認理解。

## 5. 進度

見 `PROGRESS.md`。
