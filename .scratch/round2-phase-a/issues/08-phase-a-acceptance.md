# 08: Phase A 驗收

**Status:** resolved
**Blocked by:** 02, 03, 04, 05, 06, 07

## What to build
確認 Phase A 沒有破壞既有 baseline 與 SFT pipeline，之後才進入 Phase B。

## Acceptance Criteria
- [x] 兩套測試在票 01 的環境中全綠（或只剩票 01 記錄過的、有理由的 skip）。
- [x] `python -m adlresearch.materialize experiments/R000_seller.yaml --expect-students 12 --repeats 1 --opponents ta --dry-run-only` 座位檢查通過（mock，不啟動 vLLM）。
- [x] analyzer → metrics → report 在 mock fixture 上串起來跑通，report 顯示美元判定。
- [x] `adlresearch.preflight --mode eval` 在本機（無 GPU）執行不崩潰並給出 WARN/FAIL 清單。
- [x] runbook 列出新的標準流程：preflight → dry-run → run → analyzer → metrics → report → sync pack。
- [x] 在本票 `## Comments` 記錄：每項的實際輸出摘要、未能在本機驗證的項目（需 GPU 的部分）。

## Comments
驗收環境：`.venv-cpu`（票 01）。

1. **兩套測試**：`.venv-cpu/Scripts/python.exe -m pytest` -> **241 passed, 1 skipped, 0 failed**（約 80 秒）。唯一的 skip 是票 01 已記錄的 `training/tests/test_sft.py:263`（缺 torch，`importorskip`）。基線（票 01）為 183 passed + 1 skipped，Phase A 新增 58 個測試，既有測試全部通過、沒有被修改成放寬（只有 `tests/test_metrics.py` 依票 02 把門檻改為美元）。
2. **materialize dry-run**：照字面執行 `python -m adlresearch.materialize experiments/R000_seller.yaml --expect-students 12 --repeats 1 --opponents ta --dry-run-only` -> exit 1，`FAILED: B1.persona_ref: personas/strategy_v1_seller.md does not exist`。這是**既有、預期的狀態**：R000 是 4 變體設計模板，Strategy v1 persona 與 Official-SFT checkpoint 尚未存在（config 檔頭已註明，屬 Phase B 的產出），與 Phase A 的改動無關。改用 stand-in（把這兩個 ref 換成暫存目錄的替身檔，其餘 config 不變，同 `tests/test_materialize.py` 的做法）執行同一個 CLI -> `seats OK: 3 markets/1 economy, expected {'role': 'seller', 'students': 12, 'ta_anchors': 3, 'per_market': 5, 'markets_per_economy': 3, 'repeats': 1}`，exit 0，沒有啟動 vLLM。`tests/test_materialize.py::test_dry_run_seats` 也持續通過。**驗收條件以 stand-in 版本判定為通過；字面指令要等 Phase B 建立 persona / checkpoint 後才會過。**
3. **analyzer -> metrics -> report（mock fixture 複本）**：`analyzer`：450 turns / 15 agent-markets；`metrics --boot 500`：15 agent-markets, 4 comparisons；`report --metrics ... --tracker-out ...` 成功。R000 顯示 completed (mock)、市場時間 gate PASS、B0 no_call gate PASS (0.0%)、失敗分布表，且判定表以美元為主（例：B1-B0 Δ = -143.90 美元，只有 1 個 block 無法估 CI -> 無法區分；錨點 Δ -4.461 僅作參考欄位）。experiments/ 內的 R000b / R010 / R011 顯示為 pending。（自動化版本見 `tests/test_report.py::test_analyzer_metrics_report_chain`。）
4. **preflight**：`python -m adlresearch.preflight --mode eval` 在本機（Windows、MX350、無 CUDA 版 torch / vllm）不崩潰，exit 1，**2 PASS, 6 WARN, 6 FAIL**。FAIL：torch、vllm 未安裝、驅動 516.40 < 580、nvcc 不存在、可用顯存 1.6 GB < 21、可見 RAM 15.8 GB < 28；WARN：transformers / peft / trl 未安裝（eval 不需要）、cuda 無法詢問、gpu_processes（obs64 等）、git dirty。
5. **runbook**：`LAB_3090_RUNBOOK.md` 新增「標準流程（Phase A 之後）」：preflight -> dry-run -> run -> analyzer -> metrics -> report -> sync pack（並指出本機 unpack 再 report）。
6. **未能在本機驗證（需要 GPU / 實驗室環境）**：實際 vLLM 啟動與 `--real` 評估；`sft_run` 的真實訓練（只測了 `steps=()` 的 ledger 路徑與 `--run-id` 邏輯）；`02_sft.ipynb` 在 Colab 上的實跑（只驗證 JSON 與各 cell 語法）；preflight 在有 GPU 的 WSL 上的 PASS 路徑（只有 mock probes 覆蓋）；sync 在 WSL / 真實 SFT work dir 上的行為；字面版 R000 dry-run（見第 2 項）。
7. 另：把 report 的失敗分布表中 manual-label 類別（F5/F7）缺值顯示由 `None (無資料)` 改為 `無資料`（本票順手修正，票 04 的 golden 不受影響）。
