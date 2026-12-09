# 06: Artifact 同步 `adlresearch.sync`（A5）

**Status:** ready-for-agent
**Blocked by:** 01
**決策：** 獨立模組，不放在 report 底下（2026-12-09 使用者核准）

## What to build
降低從實驗室機器把結果帶回本機的成本：
- `python -m adlresearch.sync pack RUN_DIR ... --out X.tar.gz [--include-transcripts]`：只打包白名單內的小檔（manifest.json、analysis/**、scores.jsonl、standings.*、summary.json、economy_stats.json、metrics 輸出、SFT 的 metadata / adapter_check / train_log / vllm_check / sft_run.log），附 SHA256SUMS；單檔超過上限（預設 50 MB）時排除並列出。
- `python -m adlresearch.sync unpack X.tar.gz --runs-dir runs`：驗證 checksum；若本機已有較新的 manifest（written_at 較晚）則拒絕覆寫並說明。

## Acceptance Criteria
- [ ] pack → unpack 來回後每個檔案 hash 相同。
- [ ] 超過大小上限的檔案被排除並在輸出中列出；adapter 權重預設不打包。
- [ ] 被竄改的檔案在 unpack 時被拒絕。
- [ ] 拒絕路徑穿越（tar 內含 `..` 或絕對路徑）。
- [ ] runbook「帶回來的東西」一節改為 pack / unpack 指令。
