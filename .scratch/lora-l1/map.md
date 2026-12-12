# LoRA L1 — map

計畫：`refine-logs/EXPERIMENT_PLAN_LORA_L1.md`（v2，Conditional GO）。授權：只有 01、02（CPU）。

## Decisions so far
- 2026-12-12 使用者審查：見計畫 §13。
- 2026-12-12 R080：G-A CONTINUE（issues/01）。
- 2026-12-12 R081 build：G-B STOP，Q9 bulk 36 < 50；tokcheck 待 tokenizer（issues/02）。
- 2026-12-12 Q9：使用者選 (a)，bulk 36 列為限制；G-B PENDING（等 tokcheck）。
- 2026-12-12 R081：G-B PASS（排除 5 個 raw_arguments 截斷的 context；Q9 列為限制）。R083 重估 3.1 GPU-h，合計 8.1。等 R082 授權。
