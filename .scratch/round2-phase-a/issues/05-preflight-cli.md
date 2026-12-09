# 05: `adlresearch.preflight` 環境預檢（A4）

**Status:** ready-for-agent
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
- [ ] 所有外部呼叫有 timeout；工具不存在時降級為 WARN，不崩潰（在無 GPU 的 Windows 上可執行）。
- [ ] 每項檢查都可單獨用 mock 測試；測試涵蓋 PASS / WARN / FAIL 與「找不到 nvidia-smi」。
- [ ] 門檻值集中定義並註明來源（runbook 或 pyproject）。
- [ ] runbook 在 materialize / sft_run 之前加上一行 preflight 指令。
