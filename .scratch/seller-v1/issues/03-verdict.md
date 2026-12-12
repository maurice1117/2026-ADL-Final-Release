# 03: 統計與判定

**Status:** ready-for-agent
**Blocked by:** 02
**依據：** 計畫 §5.4、§6（已登記，不得修改）

## What to build
- 研究者執行 summarize 後，可以拿到一份能直接用來做部署決定的報告：每個指標的配對差與 95% CI、各 persona 的 PASS／FAIL／INVALID、對應的 seller 組合，以及依 agent 分開的結果。
- 統計：分析單位是 context。每個 context、persona 先對 4 次生成取平均，再算 persona − S1 的配對差，做 percentile bootstrap（對 context 重抽 10,000 次，seed 20261213）。
- 依 §6 判定：先檢查工程條件（INVALID），再檢查 M1 的地板條件（S1 重新生成的 M1 < 0.02 → M1 INVALID，只能用 M2），最後判定 S2a、S2b 的 PASS／FAIL，並對應到 §6 的結果表。
- 摘要中必須寫明：PASS 不代表利潤提升；多重比較未校正；以 context 為單位的 CI 偏窄（只有 3 個 agent）；某個效果只來自單一 agent 時要明確標出。
- 輸出 JSON 與 Markdown 兩種格式，並在本機可以獨立重算。

## Acceptance criteria
- [ ] 用構造的數值涵蓋 §6 判定表的每一列：都 PASS、只有一個 PASS、都 FAIL、INVALID、M1 地板條件（測試）。
- [ ] 安全指標用 CI **上限**和容忍值比較；X3 用點估計和 0.95 比較（測試）。
- [ ] bootstrap 固定 seed 時結果可重現（測試）。
- [ ] 報告列出各 M2 的分母與依 agent 分開的 M1–M3。

## Comments
