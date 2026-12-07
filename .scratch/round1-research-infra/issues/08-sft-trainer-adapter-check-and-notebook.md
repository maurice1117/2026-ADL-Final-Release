# 08: SFT Trainer、Adapter 檢查 ＋ 02_sft Notebook

**Status:** ready-for-agent
**Blocked by:** 07
**平行：** Wave C，可與 04、09 同時進行
**Spec：** Buyer / Seller SFT Pipeline（stories 19–26）、LoRA Checkpoint Management（stories 27–33）、Colab Training Notebooks（stories 35、37–41）

## Objective
提供單一、可重現的 SFT entry point（role × smoke／full），產出合乎提交規格的 PEFT adapter，並在 Colab 上完成 M1b smoke gate（記憶體、速度、adapter 生效、tool call 可解析）。

## Scope
**包含**
- 訓練 config 檔（plan §6.3 固定值）：r=16、α=32、dropout 0.05、target = LM 的 attn + MLP、lr 1e-4、cosine、warmup 3%、1 epoch、有效 batch ≈ 32k tokens、seed 0。不提供搜尋功能。
- 啟動前檢查：rank > 32、DoRA、vision／embedding／lm_head target → 拒絕。
- 訓練：使用 07 的輸出；fused／chunked cross-entropy；啟動時回報 linear-attention kernel 是否啟用；定期記錄 val-loss；可從最近 step resume。
- Smoke 模式：seller 64 條、30 step；回報 GPU 記憶體峰值與 tokens/s。
- 匯出：只輸出 `adapter_config.json` + `adapter_model.safetensors`；旁邊另存 metadata（role、data hash、config hash、git commit、steps、val-loss、硬體、wall time、safetensors hash）。中間 checkpoint 只存 Drive。
- Adapter 檢查：rank、target、base model、權重 key 命名（`model.layers.*` 或 `model.language_model.layers.*`）。
- `notebooks/02_sft`：GPU runtime；clone 指定 commit → 安裝（含 linear-attention kernel）→ `download.sh` → 呼叫 `training/` entry point（參數 role、mode）→ 輸出到 Drive → **vLLM 載入測試**：同一 prompt 下輸出與 base 不同、tool call 可被 `qwen3_coder` 解析 → 列印環境與 GPU-h。

**不包含**：超參數搜尋、任何進階訓練技術；完整訓練的執行（R030／R031 屬實驗）。

**檔案歸屬（獨占）**：`training/` 下的 SFT、adapter 檢查模組、訓練 config 檔、`notebooks/02_sft`。若需 `download.sh` 補抓項目，在本 ticket 內修改（06 已完成）。

## Acceptance Criteria
- [ ] 違規 config（rank 64、DoRA、含 lm_head）被拒絕。
- [ ] 本機 CPU 可用極小模型或 mock 跑通 entry point 的參數解析與檢查流程（不需真的訓練 Qwen）。
- [ ] 在 Colab 上 smoke 模式完成並回報記憶體峰值、tokens/s、kernel 狀態（對應 tracker R012）。
- [ ] 輸出 adapter 通過 adapter 檢查，且通過官方 `check_submission.py` 對 checkpoint 的檢查。
- [ ] vLLM 載入測試：adapter 生效、tool call 可解析；失敗時 notebook 明確停止。
- [ ] 中斷後可 resume；metadata 欄位齊全。
- [ ] Notebook 不含訓練邏輯；`training/` 不 import 研究套件。

## 所需讀取的文件
- `refine-logs/EXPERIMENT_PLAN.md` §5 M1b、§6.1–§6.3、§8.2
- `docs/SUBMISSION.md`（LoRA 規則）、`training/README.md`
- `adlmarket/serving.py`（LoRA 載入、`lora_rename`）、`configs/models.yaml`、`run_local.sh`
- `agents/example_student/*/checkpoint/adapter_config.json`（格式範例）
- `pyproject.toml`（transformers／peft／trl 版本與 kernel 註解）
- Ticket 07 的輸出格式

## 測試及驗證方式
- pytest（CPU）：config 驗證、adapter 檢查（用 example_student 的 identity adapter 與造壞的 adapter）、metadata 寫入。
- Colab（GPU，約 0.5 GPU-h）：smoke run + vLLM 載入測試，即 R012；結果寫入 tracker。
