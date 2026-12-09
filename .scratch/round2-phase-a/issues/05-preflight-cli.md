# 05: `adlresearch.preflight` 環境預檢（A4）

**Status:** resolved
**Blocked by:** 01
**依據：** `docs/research/LAB_3090_RUNBOOK.md` 第一輪實際遇到的失敗

## What to build
`python -m adlresearch.preflight [--mode eval|sft] [--json]`：在花 GPU 時數前，一次列出所有環境問題，每項給 PASS / WARN / FAIL 與修正提示。任何 FAIL → exit 1。

檢查項目：
- Python 3.11/3.12；torch、vllm、transformers、peft 版本與 pyproject 釘選一致
- CUDA 可用；NVIDIA 驅動主版本 ≥ 580
- `nvcc` 存在（eval 與 sft 都需要）
- 可用顯存：eval ≥ 21 GB（vLLM 0.85 × 24 GB）
- 殘留 GPU 程序（nvidia-smi compute-apps）
- 可見 RAM ≥ 28 GB（WSL OOM）
- sft：fla、causal-conv1d 可 import（只 WARN）
- eval：TA LoRA 存在
- git dirty（WARN）

## Acceptance Criteria
- [x] 所有外部呼叫有 timeout；工具不存在時降級為 WARN，不崩潰（在無 GPU 的 Windows 上可執行）。
- [x] 每項檢查都可單獨用 mock 測試；測試涵蓋 PASS / WARN / FAIL 與「找不到 nvidia-smi」。
- [x] 門檻值集中定義並註明來源（runbook 或 pyproject）。
- [x] runbook 在 materialize / sft_run 之前加上一行 preflight 指令。

## Comments
- 新增 `adlresearch/preflight.py`（`python -m adlresearch.preflight [--mode eval|sft] [--json] [--repo .]`）：python 3.11/3.12、torch/vllm/transformers/peft/trl 版本（pin 從 `pyproject.toml` 讀，torch 以 2.11 前綴比對；該 mode 必需者不符 = FAIL，非必需 = WARN）、torch.cuda、驅動主版本 >= 580、nvcc（含 `CUDA_HOME`）、可用顯存（eval >= 21 GB = FAIL；sft 只 WARN）、殘留 GPU 程序（WARN）、可見 RAM >= 28 GB（FAIL）、sft 的 fla / causal_conv1d（只 WARN）、eval 的 TA LoRA、git dirty（WARN）。任何 FAIL -> exit 1。
- 所有外部呼叫經 `Probes`（subprocess 一律有 timeout；找不到工具 / timeout 回傳 `CmdResult(missing/timed_out)`，對應檢查降為 WARN，不崩潰）。門檻集中在檔頭常數並註明來源（runbook 或 pyproject）。torch.cuda 與 kernel import 用子行程探測，不在本行程 import torch。
- 偏離：「nvcc 存在」找不到時為 FAIL（它本身就是被檢查的對象，runbook 記錄 vLLM 會因此起不來）；只有「依賴 nvidia-smi 的檢查」在 nvidia-smi 不存在時降為 WARN。
- runbook：section 1（eval）與 section 2（sft）在 materialize / sft_run 之前加了 `adlresearch.preflight` 一行。
- 測試 `tests/test_preflight.py` 15 個（每項檢查 PASS/WARN/FAIL、找不到 nvidia-smi、timeout、CLI exit code 與 json、以及用真 probes 在本機跑不崩潰）。兩套測試共 **221 passed, 1 skipped**（skip 同票 01）。
- 本機（Windows、MX350、無 CUDA 版 torch）實際執行 `--mode eval`：exit 1，6 FAIL（torch、vllm、driver 516、nvcc、vram、ram 15.8 GB）、6 WARN、2 PASS，未崩潰。
