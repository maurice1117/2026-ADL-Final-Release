# C1 — Policy・Trajectory・Reward

日期：2026-12-07　狀態：已預講，暫停（先完成 lessons 0003、0004）
先備：lesson 0001（persona）、0002（市場運作）

## 1. Policy（策略）
**Policy = 看到目前狀況後，決定下一個動作的規則。** 寫成 π(動作 | 觀察)。

在本專案中：
- **Policy 本體** = Qwen3.5-4B + 我們的 LoRA + 一個 persona（所以一個角色有 3 個 policy）。
- **輸入（觀察）** = system prompt（規則、persona、私有 situation）＋ 最近 6 個 turn ＋ 本 turn 的 user message（看板、訊息、自身狀態）＋ `private_state`。
- **輸出（動作）** = 一個 tool call，例如 `set_price`、`accept_offer`、`wait`。

LLM 是**隨機**的 policy：temperature 0.7 時，同一個觀察可能產生不同動作。

## 2. Trajectory（軌跡）
**Trajectory = 一個 agent 在一場市場中「觀察 → 動作 → 觀察 → 動作 …」的完整紀錄，加上最後的結果。**

官方資料 `miulab/ADL26W-final-train` 的每一列就是一條軌跡：
`messages`（觀察與動作交錯）＋ `outcome`（成交價、profit 等）。

## 3. Reward（獎勵）
**Reward = 衡量軌跡好壞的數字。** Seller 是 profit，Buyer 是 surplus。

關鍵難點：一場市場有 30 次動作，但獎勵只在最後才知道，而且受對手、隨機順序、抽樣運氣影響。
→ 很難判斷「是哪一個動作」造成高分。這叫 **credit assignment（功勞分配）問題**。

## 4. 為什麼這是骨幹
所有訓練技術都只是在回答兩題：

| 技術 | 學誰的軌跡？ | 用什麼訊號？ |
|---|---|---|
| SFT（baseline） | 給定的資料（官方／規則策略） | 全部照抄，每個動作權重相同 |
| Reward-filtered SFT | 模型自己（或其他 agent） | 只留高獎勵的軌跡再照抄 |
| DPO | 成對的軌跡 | 好的比壞的機率更高 |
| RL／GRPO | 模型自己、即時產生 | 依獎勵增減每個動作的機率 |

**SFT 的核心性質**：它學的是「資料裡的 agent 怎麼做」，不是「怎麼做最好」。資料的好壞上限，就是 SFT 的上限。

## 5. Active Recall（請用自己的話回答，不要回頭看）
1. 在本專案中，policy 的輸入和輸出分別是什麼？
2. 如果直接用全部 1,091 條官方 buyer 軌跡做 SFT，模型學到的是「最好的買法」還是別的？為什麼？
3. 一條 buyer 軌跡最後 surplus 很高。能不能因此斷定其中第 12 個動作是好動作？請說明原因。
4. 用「學誰的軌跡／用什麼訊號」區分 SFT 和 RL。
