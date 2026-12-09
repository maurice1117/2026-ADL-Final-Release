# 08: Phase A 驗收

**Status:** ready-for-agent
**Blocked by:** 02, 03, 04, 05, 06, 07

## What to build
確認 Phase A 沒有破壞既有 baseline 與 SFT pipeline，之後才進入 Phase B。

## Acceptance Criteria
- [ ] 兩套測試在票 01 的環境中全綠（或只剩票 01 記錄過的、有理由的 skip）。
- [ ] `python -m adlresearch.materialize experiments/R000_seller.yaml --expect-students 12 --repeats 1 --opponents ta --dry-run-only` 座位檢查通過（mock，不啟動 vLLM）。
- [ ] analyzer → metrics → report 在 mock fixture 上串起來跑通，report 顯示美元判定。
- [ ] `adlresearch.preflight --mode eval` 在本機（無 GPU）執行不崩潰並給出 WARN/FAIL 清單。
- [ ] runbook 列出新的標準流程：preflight → dry-run → run → analyzer → metrics → report → sync pack。
- [ ] 在本票 `## Comments` 記錄：每項的實際輸出摘要、未能在本機驗證的項目（需 GPU 的部分）。
