# Research Map — ADL 2026 Final（Technique Landscape 第一輪）

狀態：第一輪文獻調查，2026-12-07。依據 `docs/research/PROBLEM_ANALYSIS.md`。
**只做調查，不含實作、不含訓練方案選擇**（選擇權在使用者，見 AGENTS.md #11）。
技術細節見 `TECHNIQUE_CATALOG.md`。

## 0. 證據等級與調查範圍（先讀這段）

| 項目 | 實況 |
|---|---|
| 深入整理論文 | 8 篇（額度上限），全部以 **arXiv 摘要（官方 API 取得）** 為依據；**未讀全文與方法章節** |
| 驗證 | 本機缺 `verify_papers.py`，改以 arXiv API 逐篇核對 ID／標題／作者／年份，8 篇皆存在（標 ✅ arXiv-API） |
| 僅看搜尋摘要、未驗證的候選 | MERIT/AgoraBench（2602.10467，arXiv API 已核對存在）、ToolRL（2504.13958，同）、2604.16472、2509.06341、2507.03018、2606.14179：只列名，不作為結論依據 |
| 缺口 | 方向 2（Planning／Memory／Tool Calling）**沒有任何一篇深讀**；該方向內容出自一般知識與本作業程式碼，已標 [推論] |
| 時效 | 其中數篇是 2026 年的 preprint，未經同儕審查，且出自單次搜尋；數字請當作方向性參考 |
| 來源類型 | 全部為 preprint（NeurIPS 2026 的 "When the Loop Closes" 僅見搜尋摘要，未核實） |

## 1. 八篇深入整理論文

| # | 論文 | 方向 | 一句話結論（摘要所述） | 對本作業的意義 | 狀態 |
|---|---|---|---|---|---|
| P1 | Fu et al. 2023, *Self-Play and In-Context Learning from AI Feedback* — [2305.10142](https://arxiv.org/abs/2305.10142) | 1, 4 | 買賣雙方 LLM 自我對弈 + 第三方 critic 回饋放進 context，可改善成交價；**只有較強的模型能吸收回饋**，較強者也更容易談崩 | 提醒：4B 模型可能無法靠 in-context 回饋自我改進；「談崩風險」對應我方的 no-deal | ✅ arXiv-API |
| P2 | Xia et al. 2024, *Measuring Bargaining Abilities of LLMs* — [2402.15813](https://arxiv.org/abs/2402.15813) | 1, 2 | **Buyer 比 Seller 難**，加大模型也不明顯改善；OG-Narrator（程式化出價 + LLM 負責措辭）把 buyer 成交率 26.67%→88.88% | 最直接的 buyer 側證據；但「硬規則控制價格」在本作業**不可用**（只能訓練 LoRA，無外掛邏輯），只能把它當成「決策應該被約束」的啟發 | ✅ arXiv-API |
| P3 | Bansal et al. 2025, *Magentic Marketplace* — [2510.25779](https://arxiv.org/abs/2510.25779) | 1, 5 | 雙邊市場模擬；規模變大表現急降；**severe first-proposal bias**（回應速度比品質多 10–30× 優勢）；存在被操弄的漏洞 | 與我方環境最相近的失敗模式清單：buyer 接受第一個 offer、被假訊息誘導。可直接當 error taxonomy 的起點 | ✅ arXiv-API |
| P4 | *AgenticPay* — [2602.06008](https://arxiv.org/abs/2602.06008) | 1, 5 | 160 個任務、8 種市場拓撲；最強模型 GlobalScore 僅 42.3/100；市場從雙邊變多邊平均 −5.7，**open-weight 模型最多 −11.5** | 支持「多賣家競爭情境下小模型會明顯退化」；但是**多模態**任務，遷移性有限 | ✅ arXiv-API |
| P5 | Chen et al. 2023, *FireAct* — [2310.05915](https://arxiv.org/abs/2310.05915) | 3, 4 | 以 GPT-4 產生的 500 條軌跡微調 Llama2-7B，HotpotQA +77%；**多任務／多提示方式的軌跡更多樣 → 更好** | 「教師軌跡 SFT」的基本證據；本作業教師來源受限（見 Catalog 風險） | ✅ arXiv-API |
| P6 | Chen et al. 2024, *Agent-FLAN* — [2403.12881](https://arxiv.org/abs/2403.12881) | 3, 4, 5 | 現行 agent 語料把「格式遵循」與「推理」糾纏在一起；拆開重設計 + 加入**負樣本**降低幻覺 | 與官方訓練資料的分布落差、tool-call 格式失敗直接相關 | ✅ arXiv-API |
| P7 | Singh et al. 2023, *ReST-EM* — [2312.06585](https://arxiv.org/abs/2312.06585) | 4 | 用模型自己取樣 + **二元回饋過濾** + 微調，重複幾輪；超越只用人類資料微調（數學／程式，PaLM-2） | 「自產軌跡 → 用 profit/surplus 過濾 → SFT」的理論根據；但證據來自可驗證的數學題，**非對抗性多智能體**，需自行驗證 | ✅ arXiv-API |
| P8 | Laskar et al. 2026, *SFT or RL for Tool-Calling Agents?* — [2609.17848](https://arxiv.org/abs/2609.17848) | 3 | Qwen3 0.6B–32B：**LoRA SFT 在分佈內最強**（18 設定中贏 15）；跨資料集 GRPO 僅小幅領先（平均 <1 分）；LoRA 優於全參數 | 對「是否值得做 RL」提供保守證據；但任務是 tool-calling 準確度，**不是**多輪對抗式獲利 | ✅ arXiv-API |

> 方向編號：1 市場／談判　2 決策／規劃／記憶／工具　3 小模型後訓練　4 軌跡生成／過濾／蒸餾　5 評估／錯誤分析／穩健性

## 2. 全景（各方向的證據重量）

| 方向 | 本輪證據 | 信心 | 主要缺口 |
|---|---|---|---|
| 1 市場／談判 | P1 P2 P3 P4（皆為「LLM 在這些環境做不好」的診斷型） | 中：診斷充足 | **沒有任何一篇提供在多賣家、多品項、行動經濟受限環境下訓練 4B 模型的成功配方** |
| 2 決策／規劃／記憶／工具 | 無深讀 | **低** | 需第二輪：ReAct 類、memory/scratchpad 管理（對應 `private_state` 1,000 字元）、tool-call 可靠度 |
| 3 小模型後訓練 | P5 P6 P8（+ 候選 ToolRL） | 中 | 證據都在**單人、可驗證**任務；我方是**多人對抗、獎勵為雜訊很大的均值** |
| 4 軌跡／過濾／蒸餾 | P5 P6 P7 | 中 | 本作業無教師模型（不使用付費模型需另行同意，見 PROBLEM_ANALYSIS D4）；自博弈資料的品質與成本未驗證 |
| 5 評估／錯誤分析／穩健性 | P3 P4 P6 | 中低 | 缺統計面（變異、seed 數、對手多樣性）的文獻；本專案 Dev/Held-out 設計靠自己 |

## 3. 跨論文的共同觀察

**已有文獻支持（來自摘要）**
- 小／中型 LLM 在買賣談判中普遍表現不佳，buyer 側更難（P1, P2, P4）。
- 市場規模／競爭者變多時，表現下降（P3, P4）。
- 用更多樣、結構化良好的 agent 軌跡做 SFT 對小模型有效（P5, P6）。
- 對小模型的 tool-calling，LoRA SFT 往往已足夠，RL 邊際效益小（P8，單一研究）。

**文獻沒有回答、本作業必須自己驗證的**
1. 官方 2,299 條軌跡在**現行引擎**下是否仍有用？（分布落差見 PROBLEM_ANALYSIS §6）
2. 自博弈 / 自產軌跡 + profit 過濾能否在這個**非穩態、多人、獎勵含大量運氣**的環境產生正向訊號？（P7 的假設在此不成立得很可能，需 pilot 驗證）
3. 4B 模型的**實際失敗行為**是什麼？— **AGENTS.md #2 要求先分析失敗行為再提訓練方法；這份文獻圖不能代替那個 pilot**。

## 4. 與 AGENTS.md 原則的對照

- #1 優化須有證據：每項技術的證據等級已在 Catalog 標出；多項只有「類比」證據。
- #2 先分析失敗行為：**尚未做**。建議下一步為 base model vs TA 的低成本 pilot（PROBLEM_ANALYSIS §10 已列）。
- #3 新技術需先向使用者解釋並確認理解：Catalog 中標「需先解釋」的項目（RL／GRPO、DPO 類偏好學習、自博弈迴圈）在使用者確認前**不應啟動**。
- #6 不自動大量搜尋／付費運算：本輪未啟動任何運算或付費服務。
- #8 Research Wiki：8 篇已 ingest（`research-wiki/papers/`，3 條 edge）；`gap_map.md` 尚未更新。

## 5. 候選但**未深讀**（第二輪若使用者同意）

| 候選 | 為何值得看 | 目前證據 |
|---|---|---|
| MERIT / AgoraBench [2602.10467](https://arxiv.org/abs/2602.10467) | 含 deception、monopoly 等 9 種設定與以效用為基礎的指標；摘要稱微調與 MERIT 引導的 in-context learning 可提高成交率 | 僅摘要首段；與我方「欺騙／壟斷」議題直接相關 |
| ToolRL [2504.13958](https://arxiv.org/abs/2504.13958) | 工具使用的 GRPO 獎勵設計（格式 + 正確性分項） | 僅摘要 |
| 2604.16472（雙邊交易環境兼 RL 訓練環境） | 唯一提到「benchmark 兼 RL 環境、open-weight 模型」的候選 | 僅搜尋結果摘要，**ID 未用 arXiv API 核對** |
| ReAct、Reflexion、memory/scratchpad 管理 | 填補方向 2 缺口 | 尚未搜尋 |
| DPO/KTO 類偏好學習、τ-bench 類 agent 評估 | 偏好資料可由 profit 排序產生；τ-bench 風格的可重現評估 | 尚未搜尋 |
