# 05: 實驗室 runbook

**Status:** resolved
**Blocked by:** 03, 04
**依據：** 計畫 §8；AGENTS.md 第 14、15 條

## What to build
- 使用者照著就能在實驗室機完成 R090、把結果帶回本機重算的完整指令清單。
- 依 AGENTS #15：
  - 交出指令前先確認 commit 已 push 到 fork，寫明完整 sha。
  - 實驗室機用 `git fetch` 加 `git checkout <完整 sha>`，不用 `git pull`。
  - 先查 `runs/R090/manifest.json` 是否已存在；已存在就改用 resume。
  - 每段指令標明執行位置（本機 PowerShell／實驗室 Windows PowerShell／實驗室 WSL bash），不同位置的指令不放在同一個程式碼區塊。
- 依 AGENTS #14：最後一步把 `adl_return_R090*.tar.gz` 複製到實驗室機桌面（用 `xdg-user-dir DESKTOP`，用 `cp` 不用 `mv`）。
- 附上本機獨立重算 summary 並和實驗室版本比對的步驟。

## Acceptance criteria
- [x] runbook 中的指令在本機用 mock 或 dry-run 跑通。
- [x] 包含 AGENTS #14 的桌面複製步驟，而且放在流程最後。
- [x] 包含 AGENTS #15 的 push 確認、完整 sha、run 狀態檢查與執行位置標示。
- [x] 寫明 12/17 截止與退路（B0 × 3）。

## Comments

2026-12-13（Sonnet）：完成。runbook 寫在 `docs/research/LAB_3090_RUNBOOK.md` 的新節「8. R090」（附加內容，沒動其他節）；測試累計 39 個全過。
- 流程：0 本機 push + sha 確認 → 1 實驗室 fetch/checkout + 查 R010／R090／SR-V1 → 2 prepare + precheck（CPU）→ 3 vLLM → 4 run（或 --resume）→ 5 summarize + 打包 + **最後一步複製到桌面** → 6 本機解壓、獨立重算、`compare`。每個程式碼區塊只屬於一台機器，測試會檢查。
- 新增 `compare` 子命令：比對實驗室與本機重算的 `summary.json`，應印 `IDENTICAL`。
- mock 端到端測試（`test_runbook_flow_end_to_end_with_mock`）：prepare → precheck → run（1,080 筆）→ summarize → sync pack/unpack → 本機重算 → compare，全部在 CPU 上跑通；**真正的 vLLM／GPU 指令沒有執行**。
- **尚未做：** 我不能 push，所以 runbook 的 `<完整 sha>` 是占位符；交給使用者時要先 push 到 `fork` 並填入。`SR-V1: 1.5` 也要使用者自己寫入 `lab_caps.yaml` 並 push。
- 沿用 R046 的 vLLM 指令與「只載入 base model」做法（B0 的 LoRA 是 identity）；若實驗室 vLLM 實際需要載入 LoRA，要使用者確認。
