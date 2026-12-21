# Next Phase 01：seller persona、buyer 校正、seller LoRA 蒸餾

**Status:** 01–04 ready-for-agent（使用者 2026-12-21 核准 R095、R096）；05–06 needs-triage，等 R096 的結果

研究內容以 `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_01.md` 為準；ticket 與計畫不一致時，以計畫為準並回報。
背景：`refine-logs/NEXT_PHASE_DIAGNOSIS_01.md`、`refine-logs/NEXT_PHASE_RESEARCH_BRIEF_01.md`。

## 共同限制（每張 ticket 都適用）

- 不修改 `adlmarket/`、`agents/`、`experiments/lab_caps.yaml`、L1 既有模組的行為；新功能寫成新模組或新子命令。
- 不讀 `runs/R045b`、`runs/R045_analysis/`、`tmp/r045_smoke/`；E2、E3、H1–H3 不用；E4–E6 只評估；E7 只當訓練資料。
- GPU 執行要等使用者放行，且對應的里程碑已由使用者寫入 `lab_caps.yaml`。
- 測試依 AGENTS.md 第 16 條：預期值用程式算、spec 數字寫成 assert、commit 前跑完整 pytest。
- 給實驗室的指令依 AGENTS.md 第 14、15 條。

## Tickets

| # | 標題 | Blocked by | 需要 GPU |
|---|---|---|---|
| 01 | R095 buyer 校正：設定與 CPU 檢查 | — | 否 |
| 02 | Seller persona 產生器與凍結 | — | 否 |
| 03 | R096 市場設定與 seller 市場分析模組 | 02 | 否 |
| 04 | R095／R096 實驗室 runbook 與執行 | 01、03 | 是 |
| 05 | 規劃器 seller 與蒸餾資料產生器（條件式） | 03；使用者在 R096 之後的決定 | 否 |
| 06 | R098–R100 蒸餾訓練、離線 gate、市場（條件式） | 05 | 是 |
| 07 | R101 seller list 倍數組合在 E6（計畫 02 §2） | — | 否（CPU 工程） |
| 08 | Buyer 缺口診斷（計畫 02 §4） | — | 否 |
