# 01: CPU 測試環境與綠燈基線

**Status:** resolved
**Blocked by:** None (can start immediately)
**來源：** Round 02 Phase A Implementation Prompt（前置工作）

## What to build
在本機（Windows，無 GPU）建立一個**不安裝 vllm / torch** 的輕量 CPU 測試環境，讓 `tests/` 與 `training/tests/` 能用一行指令跑起來，作為之後每張票的綠燈基線。

## Acceptance Criteria
- [x] 有一行可重現的指令建立環境並執行兩套測試（例：獨立 venv + 最小依賴 + `pip install -e . --no-deps`），寫進 `training/README.md` 或 runbook 的「本機測試」一節。
- [x] 不下載 vllm、torch 或任何模型權重。
- [x] 兩套測試的結果被記錄在本票 `## Comments`：通過數、失敗數；每個失敗或 skip 都註明原因（缺套件／真正的 bug／需要 GPU）。
- [x] 若有測試因缺重量級套件而無法在 CPU 環境跑，以 `pytest.importorskip` 或 marker 標記，不刪除測試。
- [x] 不修改任何研究邏輯。

## Comments
- 環境：`.venv-cpu`（uv, Python 3.11.7；pytest、pydantic、pyyaml、openai；`pip install -e . --no-deps`）。無 vllm / torch / 模型下載。一行指令寫在 `docs/research/LAB_3090_RUNBOOK.md`「本機測試」一節。
- 結果（`.venv-cpu/Scripts/python.exe -m pytest`，兩套 testpaths 一起跑）：**183 passed, 1 skipped, 0 failed**（約 80 秒）。
- 唯一 skip：`training/tests/test_sft.py:263`（chunked CE 對照）— 原因：缺 torch，已是 `pytest.importorskip`，需 torch（CPU 版即可，但本環境刻意不裝）。
- 未修改任何研究邏輯、未刪除測試。
- 備註：`training/README.md` 是繳交用範本，因此把「本機測試」放在 runbook。
