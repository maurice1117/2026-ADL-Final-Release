# 04: R095／R096 實驗室 runbook 與執行

**Status:** ready-for-agent
**Blocked by:** 01、03；使用者把 `NP-CAL`、`NP-SELLER` 寫入 `lab_caps.yaml`
**依據：** 計畫 §1.6、§2.5、§2.7；AGENTS.md 第 13–15 條；`docs/research/LAB_3090_RUNBOOK.md`

## What to build
- 在 `docs/research/LAB_3090_RUNBOOK.md` 增加 R095 與 R096 兩節。每段指令標明執行位置（本機 PowerShell／實驗室 WSL bash）。
- 交出指令前（用 `lab-run` skill 的檢查清單）：commit 已 push 到 fork 並寫明完整 sha；實驗室用 `git fetch origin` 加 `git checkout <sha>`；先查 `runs/R095a/manifest.json`、`runs/R096/manifest.json` 是否已存在；第一段指令是 preflight；`--budget-gpu-h` 和 `lab_caps.yaml` 的數字逐一核對。
- R096 分兩段：第一段只跑 rotation 0 並產出 gate 報告，請使用者貼回；GO 之後才給 `--resume` 的指令。
- 最後一步：打包 `adl_return_r095*.tar.gz`、`adl_return_r096*.tar.gz` 並複製到 Windows 桌面（AGENTS.md 第 14 條的指令）。

## Acceptance criteria
- [ ] runbook 的每個 `--budget-gpu-h` 等於 `lab_caps.yaml` 中對應里程碑的數字（R095 兩場合計 ≤ 2.0；R096 ≤ 4.5）。
- [ ] mock 端到端照 runbook 的順序跑通。
- [ ] R095 完成後：summary 依計畫 §1.5 的規則回報平均是否 ≥ $200，並附限制說明。
- [ ] R096 完成後：依計畫 §2.6 回報；結果分成已驗證的事實、可能的解釋、尚未回答的問題。
- [ ] 結果寫入 research wiki（成功或失敗都寫）與計畫的執行紀錄。

## Comments

2026-12-21：使用者核准 R095、R096，並把本 ticket 轉為 ready-for-agent。GPU 執行仍要等使用者把里程碑寫入 `lab_caps.yaml`。

2026-12-21：R095a／b 與 R096 在實驗室跑完並回傳（`adl_return_r096*.tar.gz`）。結果與三分法記錄在計畫 §7.1 與 research wiki。途中修正：`sellermarket analyze --gate` 讀不到暫停 run 的市場（commit 533b5ee，附回歸測試）；rotation 0 實測 57 分鐘，使用者把 `NP-SELLER` 提高到 5.5。
