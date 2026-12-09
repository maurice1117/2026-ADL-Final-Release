# 06: Artifact 同步 `adlresearch.sync`（A5）

**Status:** resolved
**Blocked by:** 01
**決策：** 獨立模組，不放在 report 底下（2026-12-09 使用者核准）

## What to build
降低從實驗室機器把結果帶回本機的成本：
- `python -m adlresearch.sync pack RUN_DIR ... --out X.tar.gz [--include-transcripts]`：只打包白名單內的小檔（manifest.json、analysis/**、scores.jsonl、standings.*、summary.json、economy_stats.json、metrics 輸出、SFT 的 metadata / adapter_check / train_log / vllm_check / sft_run.log），附 SHA256SUMS；單檔超過上限（預設 50 MB）時排除並列出。
- `python -m adlresearch.sync unpack X.tar.gz --runs-dir runs`：驗證 checksum；若本機已有較新的 manifest（written_at 較晚）則拒絕覆寫並說明。

## Acceptance Criteria
- [x] pack → unpack 來回後每個檔案 hash 相同。
- [x] 超過大小上限的檔案被排除並在輸出中列出；adapter 權重預設不打包。
- [x] 被竄改的檔案在 unpack 時被拒絕。
- [x] 拒絕路徑穿越（tar 內含 `..` 或絕對路徑）。
- [x] runbook「帶回來的東西」一節改為 pack / unpack 指令。

## Comments
- 新增 `adlresearch/sync.py`：`pack RUN_DIR... --out X.tar.gz [--include-transcripts] [--max-file-mb 50]` 與 `unpack X.tar.gz --runs-dir runs`。白名單（manifest.json、analysis/**、scores.jsonl、standings.*、summary.json、economy_stats.json、metadata.json、metrics 輸出、SFT 的 adapter_check / train_log / vllm_check / sft_run.log）；transcript（markets/**、inference.jsonl）需 `--include-transcripts`。封存內路徑為 `<目錄名>/<相對路徑>`，附 `SHA256SUMS`；gzip / tar 時間戳固定，所以同輸入產生相同位元組。目錄名重複會拒絕。
- 權重（`*.safetensors/.bin/.pt/...`、`adapter/`、`checkpoint/` 目錄）一律不打包，權重檔會在輸出中列為 EXCLUDED；超過上限的檔案也列出。
- `unpack` 在寫入任何檔案之前先整包驗證：成員路徑（拒絕絕對路徑、`..`、磁碟代號、反斜線、連結 / 裝置）、SHA256SUMS 存在且覆蓋所有成員、每個檔案 hash；本機 manifest 的 `written_at` 較晚時整包拒絕（相同或較舊則允許覆寫，重複 unpack 為冪等）。另有寫入目的地必須在 runs-dir 之下的二次檢查。
- runbook「帶回來的東西」改為 pack / unpack 指令（nvidia-smi / pip list 輸出仍需手動附上，不在白名單）。
- 測試 `tests/test_sync.py` 16 個（來回 hash 相同、大小上限、權重、竄改、缺 / 未涵蓋 checksum、5 種路徑穿越、symlink、較新 manifest、決定性、CLI、mock fixture）。兩套測試共 **237 passed, 1 skipped**（skip 同票 01）。
- 未驗證：未用真實的實驗室 SFT work dir 測試（只用合成與 mock fixture）；Windows 以外的平台（WSL）只依標準庫行為推定，沒實跑。
