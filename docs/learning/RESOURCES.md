# Resources

## Project primary sources (最高信任度，規則以此為準)
- `README.md`「The market in brief」 — 一頁看完市場規則。Use for: 交易環境總覽（Lesson 0002 的主要來源）。
- `docs/2026-ADL-Final.md` p.19–38 — 市場結構、資訊、tools、約束力、限制；p.21、p.47、p.53–54 與 FAQ — 評分。
- `docs/ITEMS.md` — 24 個商品、五種 kind、成本與價值的生成方式（成本 ≈ list × 0.5–0.7、價值 ≈ list × 1.2–2.0）。
- `docs/CONFIG.md` — 每個設定的預設值；grading 錨點的說明。
- `adlmarket/market.py` — 每個行動的實際效果（看板、offer、成交、品級、observation）。
- `adlmarket/engine.py` — turn 的執行順序（同時決策、隨機順序、turn 結束才上板）。
- `adlmarket/scoring.py`、`adlmarket/report.py` — profit / surplus 公式、TA 錨點、取最佳 persona。Use for: Lesson 0003 與評分速查表（`anchor_value()`、`grade()`、`standings()`）。
- `adlmarket/prompts.py`、`adlmarket/config.py` `persona_variants()` — system prompt 組裝、persona 機制。
- `agents/_ta/*/persona_*.md` — TA 的範例 persona。
- `docs/research/PROBLEM_ANALYSIS.md` — 本 repo 的問題分析（已查證的事實整理）。

## External
- Anthropic, *Prompting best practices* — "Give Claude a role"：在 system prompt 設定角色能聚焦模型行為。
  https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices
- Gode & Sunder (1993), "Allocative Efficiency of Markets with Zero-Intelligence Traders", *JPE* 101(1).
  https://doi.org/10.1086/261868 — 引擎裡的 `zi_seller` / `zi_buyer` 就是這種「零智慧」對手。
  Use for: 理解為什麼市場規則本身就決定了大部分交易結果（之後的能力課程）。

## Communities
- 課程 TA（adl-ta@csie.ntu.edu.tw，標題加 [Final Project]）— 規則疑問以 TA 回覆為準。
- NTU COOL 期末專案討論區 — 和同學交流策略。
