# 04: R042、R043 實驗設定與 persona 登記流程

**Status:** ready-for-agent
**Blocked by:** 01, 02, 03
**依據：** Round 2 修訂 §3、§5、§6

## What to build
- `experiments/R042_buyer_pilot.yaml`：M4-pilot，E1，`rotate: false`，`--repeats 2`；variants B0（identity LoRA + 官方 persona）× 3、B1（identity LoRA + `personas/strategy_v1_buyer.md`）× 3；TA 錨點 3 + 補位 1；`compute_budget_gpu_h` 2.5；里程碑 M4-pilot；AGENTS.md #4 欄位完整。
- `experiments/R043_buyer_main.yaml`（或 E2、E3 各一份，視 materialize 是否支援一份 config 跑兩個 item list）：E2 × 8、E3 × 8，其餘同 R042；上限 16 h。
- persona 登記：寫好 persona 後一行指令登記到 `frozen_registry`（kind persona），之後檔案若被修改，`check_launch` 拒絕執行。若既有指令已能做到，只寫進 runbook，不新增程式。
- **persona 檔本身不屬於本票**；測試用替代 persona 驗證流程，不得提交替代 persona 到 `personas/`。

## Acceptance Criteria
- [ ] 以替代 persona 執行 `--dry-run-only`：R042 座位符合 3 B0 + 3 B1 + TA（錨點 3、補位 1），每個 economy 1 個 buyer 市場；R043 相同。
- [ ] persona 未登記或 hash 不符時，dry-run 被拒絕（測試）。
- [ ] 預算檢查走 03 的 lab 帳本與里程碑上限。
- [ ] report 的帳本段落分開顯示兩本帳（Colab 25 GPU-h、3090 各里程碑上限），使用 03 提供的函式；golden file 更新。
- [ ] runbook 新增 R042 → gate → R043 的執行步驟（含 preflight、report、sync pack）。
- [ ] 兩套測試全綠。
