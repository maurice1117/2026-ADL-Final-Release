# 05: R084 離線評估（GPU，⛔ 待授權）

**Status:** needs-info
**Blocked by:** 04
**依據：** 計畫 §7.1、§7.2、§7.4

## What to build
- 主評估 720、persona 相容 320、shortcut 探針 ≤ 240；總數上限 1,280（程式拒絕超過）。
- 種子 `_gen_seed(0, persona_cond, tid, k)`，adapter 不進種子。
- context-level 與 agent-market cluster bootstrap 兩種 CI。
- G-E 由程式輸出 GO／NO-GO／REVIEW（V −3 pp、W +3 pp）／INVALID。
