# 0001 — Persona 在本專案中的意思

Date: 2026-12-04

## Context
使用者在讀期末專案文件時看到 "persona"，想快速理解。背景：知道 system prompt 概念、沒實作過。

## What was taught (lesson 0001)
- persona = system prompt 中屬於學生自己的那一段文字（`<<<PERSONA_SECTION>>>` 之間），≤ 8,000 字元，寫策略、風格、優先順序。
- 一個角色 = 一個 LoRA + 3 個 persona → 3 個獨立 agent；成績取最佳的那個（不是平均）。
- 交檔不足 3 個時以 persona 1 補位（2 個檔 → 1·2·1；0 個 → 空 persona）。
- persona 無法改變規則、工具、限制或計分。
- persona 改「輸入」、LoRA 改「權重」。

## Evidence of learning
尚未確認（等待使用者完成課程測驗 / 回報）。

## Next
若使用者有興趣：LoRA 與 persona 的分工、如何設計三個互補的 persona。
