# 自學清單 — ADL 2026 Final 技術概念

用法：依序拿去問 AI 助手。每個概念附「該問什麼」和「學會的標準」。
本專案的事實（規則、數字）以 repo 為準；AI 助手的回答若和下面的「本專案對照」衝突，以 repo 為準。

## 第一部：Baseline 必學（依序）

| # | 概念 | 該問什麼 | 學會的標準 | 本專案對照 |
|---|---|---|---|---|
| 1 | Policy・Trajectory・Reward | 「LLM agent 中的 policy、trajectory、reward 是什麼？什麼是 credit assignment？」 | 能說出 SFT 和 RL 在「學誰的軌跡、用什麼訊號」上的差別 | `C1-policy-trajectory-reward.md`；官方資料每列 = 一條軌跡 |
| 2 | Tool calling 與 chat template | 「LLM 的 tool call 在 token 層長什麼樣？chat template 是什麼？Qwen 的 tool call 格式？」 | 能解釋為什麼格式錯一個字就讓 turn 作廢 | 每 turn 一個 tool；`qwen3_coder` parser；8,192 token／回合 |
| 3 | 失敗行為分析（error taxonomy） | 「怎麼對 agent 的 transcript 做錯誤分類？」 | 能用能力速查表設計一份標註表 | `reference/abilities-cheatsheet.html`；AGENTS.md #2 |
| 4 | SFT／行為複製 | 「SFT 怎麼訓練對話資料？什麼是只對 assistant token 算 loss？行為複製的上限在哪？」 | 能解釋「SFT 學的是模仿，不是最佳化」 | 官方 2,299 條軌跡 |
| 5 | LoRA | 「LoRA 的原理？rank、alpha、target modules 各代表什麼？」 | 能說出 rank 變大會換到什麼、付出什麼 | rank ≤ 32、只能 language-model 層、不能 DoRA |
| 6 | 分布落差（distribution shift） | 「訓練資料和部署環境不一致時會發生什麼？怎麼緩解？」 | 能舉出官方資料哪些差異只能修格式、哪些修不了 | `PROBLEM_ANALYSIS.md` §6 對照表 |
| 7 | 評估設計 | 「比較兩個模型時，怎麼估計需要多少次評估才分得出差異？什麼是 held-out set？」 | 能說明為什麼不能只看一場市場的分數 | 錨點評分、temperature 0.7、Dev／Held-out（決策 D4） |

## 第二部：進階技術（只需初步認知）

每項只要能回答：一句話直覺、學誰的軌跡、用什麼訊號、為什麼在本專案有風險。

| 技術 | 該問什麼 | 本專案的主要風險 |
|---|---|---|
| 規則專家蒸餾 | 「用規則策略產生資料再 SFT，上限在哪？」 | 規則策略未必贏 TA |
| 負樣本訓練（Agent-FLAN） | 「Agent-FLAN 的負樣本是什麼？」 | 比例與形式需實驗 |
| Reward-filtered SFT／ReST-EM | 「ReST-EM／rejection sampling fine-tuning 怎麼運作？」 | 市場獎勵噪聲大，可能學到運氣 |
| DPO／KTO | 「DPO 和 RLHF 差在哪？偏好資料怎麼來？」 | 不同市場的分數不可直接比 |
| GRPO／RL | 「GRPO 的原理？和 PPO 差在哪？」 | rollout 成本高、credit assignment 難 |
| 自博弈與 in-context 回饋 | 「ICL-AIF（Fu et al. 2023）在做什麼？」 | 推論時不能外掛，只能當資料來源 |
| 強模型蒸餾（FireAct） | 「FireAct 怎麼用 GPT-4 軌跡訓練小模型？」 | 需付費 API，目前未同意（D4） |

## 學完一項後
回來告訴我你的理解（一兩句即可），我會用本專案的程式與規則幫你核對，並更新 `PROGRESS.md`。
