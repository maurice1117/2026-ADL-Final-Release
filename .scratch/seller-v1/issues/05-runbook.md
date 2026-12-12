# 05: 實驗室 runbook

**Status:** ready-for-agent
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
- [ ] runbook 中的指令在本機用 mock 或 dry-run 跑通。
- [ ] 包含 AGENTS #14 的桌面複製步驟，而且放在流程最後。
- [ ] 包含 AGENTS #15 的 push 確認、完整 sha、run 狀態檢查與執行位置標示。
- [ ] 寫明 12/17 截止與退路（B0 × 3）。

## Comments
