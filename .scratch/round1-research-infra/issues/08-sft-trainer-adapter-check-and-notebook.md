# 08: SFT Trainer、Adapter 檢查 ＋ 02_sft Notebook

**Status:** resolved（本機部分完成；Colab smoke R012 待跑）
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
- [x] 違規 config（rank 64、DoRA、含 lm_head）被拒絕。
- [x] 本機 CPU 可用極小模型或 mock 跑通 entry point 的參數解析與檢查流程（不需真的訓練 Qwen）。
- [ ] 在 Colab 上 smoke 模式完成並回報記憶體峰值、tokens/s、kernel 狀態（對應 tracker R012）。
- [ ] 輸出 adapter 通過 adapter 檢查，且通過官方 `check_submission.py` 對 checkpoint 的檢查。
- [ ] vLLM 載入測試：adapter 生效、tool call 可解析；失敗時 notebook 明確停止。
- [ ] 中斷後可 resume（已實作，resume 路徑需 Colab 實測）；metadata 欄位齊全（本機已測）。
- [x] Notebook 不含訓練邏輯；`training/` 不 import 研究套件。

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

## Comments

### 實作摘要（Sonnet 5.5，未 commit）
新增（未改 `adlresearch/`、07 的 `preprocess.py`、`pyproject.toml`、`.gitignore`、TA 引擎、`download.sh`）：
- `training/configs/sft_round1.json`：plan §6.3 固定值（r16/α32/dropout 0.05、q/k/v/o/gate/up/down、lr 1e-4、cosine、warmup 3%、1 epoch、batch_tokens 32768、max_len 16384、window 6、seed 0）。補了計畫未列但必要的標準值：AdamW weight_decay 0、grad clip 1.0、bf16、gradient checkpointing（非「進階訓練技術」，請確認）。
- `training/sft/config.py`：`SFTConfig`／`RunSpec`、`validate`。拒絕：rank >32 或 <1、DoRA、target 含 `lm_head`／embed／visual／vision 或不在 7 個 LM 投影內、base_model 非 Qwen/Qwen3.5-4B、max_len >16384、batch_tokens < max_len、非 cosine、未知 key（不提供 CLI 超參數旗標，故無搜尋）。smoke 預設：`max_records=64, max_steps=30, eval_every=10, val_max_samples=16, ckpt_every=10`；full：eval/ckpt 每 50 step、val 最多 200 樣本。
- `training/sft/adapter_check.py`：rank（config＋張量形狀）、base model、DoRA、modules_to_save、target 名稱、權重名須符合 `model.layers.N.*` 或 `model.language_model.layers.N.*`、無 visual/embed/lm_head、資料夾只能有那兩個檔。CLI：`python -m sft.adapter_check PATH`。測試中與官方 `check_submission.check_lora` 對 5 個案例（含壞 adapter）結論一致。
- `training/sft/planning.py`：以 seed 洗牌的 sample 參照，依 token 預算（≥32768）依序裝成 optimizer step；每個樣本單獨 forward（batch=1，互相看不到），梯度累積後除以該 step 的 target token 數。確定性，resume 依賴它。
- `training/sft/losses.py`：chunked CE——backbone 取 hidden states，只取 target 位置，lm_head＋CE 以 1024 位置為一塊並用 activation checkpoint，不產生整段 logits。CPU 測試與 `F.cross_entropy` 數值與梯度一致。
- `training/sft/kernels.py`：回報 `flash-linear-attention`／`causal-conv1d` 版本、可否 import、以及模型 modeling 檔自己的 fast-path 旗標（`enabled`）。啟動即印 `[kernels]`，未啟用會 WARNING。
- `training/sft/train.py`：entry point（`python -m sft.train --role --mode --prepared-dir --model-dir --out [--ckpt-dir] [--dry-run]`）。啟動自檢 `[ce-check]`（chunked loss 與 HF 自身 loss 相對誤差 >2% 即停）；定期 val-loss（含 step 0）；checkpoint（LoRA／optimizer／scheduler／RNG／進度）只寫 `--ckpt-dir`，保留最近 2 個，重跑同指令自動 resume，config／data hash 不符拒絕 resume；匯出只留 `adapter_config.json`＋`adapter_model.safetensors`（`base_model_name_or_path` 改寫成 `Qwen/Qwen3.5-4B`，不留本機路徑）。若預處理資料不是用真 tokenizer（`token_counter != hf_chat_template`）拒絕訓練（`--allow-approx-tokens` 僅供 dry-run／測試）。
- `training/sft/metadata.py`：`metadata.json`（見下）。
- `training/sft/prefix_check.py`：smoke 第一步，真 tokenizer 跑約 50 樣本，任何 `PrefixMismatch` 印出 prompt／full 渲染差異並 exit 1。
- `training/sft/vllm_check.py`：啟動 `vllm serve`（`--enable-lora --tool-call-parser qwen3_coder`，每請求 `enable_thinking=false`），載入做過 `model.layers.`→`model.language_model.layers.` 改名的 adapter 副本（自足實作，不 import `adlmarket`），對 8 筆真實 prompt greedy 比較 base 與 adapter：全部相同＝adapter 未生效、tool call 可解析率 <50% 皆 exit 1。
- `notebooks/02_sft.ipynb`、`training/tests/test_sft.py`（44 個測試）。

### Notebook 使用方式（R012）
填 `REPO_URL`、`COMMIT`（TODO 佔位）後，參數 `ROLE="seller"`、`MODE="smoke"`（`RUN_ID` 自動 R012）、`DRIVE_DIR`、`CACHE_DIR`；`MODE="full"` 須先設 `APPROVED_FULL=True`（需使用者同意）。流程：Drive → clone＋checkout → `pip install -e .`（含 vllm 0.25.1／transformers 5.22.1／peft 0.21.2）＋`flash-linear-attention`、`causal-conv1d`（失敗只警告，由訓練報告回報未啟用）→ `training/download.sh --cache-dir /content/cache` → **Gate 1 prefix check**（`--max-records 40` 探測資料＋50 樣本）→ preprocess（真 tokenizer；smoke 只取前 400 筆記錄、輸出到 `Drive/prepared/smoke`，存在則重用）→ `sft.train` → `sft.adapter_check`＋官方 `check_submission.check_lora` → **Gate 2 vLLM 檢查** → 環境、manifest。所有 `sh()` 失敗皆 raise 停止。訓練與 vLLM 是不同 process，同一個 GPU runtime 即可（vLLM OOM 時重啟 session 後從參數 cell 重跑，已完成階段會跳過／resume）。
- 注意：smoke 取前 400 筆記錄後 seller train 須 ≥64 筆，否則 `build_plan` 明確報錯（需調大 `SMOKE_PREPROCESS_RECORDS`）。
- 輸出：`Drive/adl2026/sft/R012_seller_smoke/{adapter/, metadata.json, adapter_check.json, train_log.jsonl, vllm_check.json}`；中間 checkpoint `Drive/adl2026/sft_ckpt/R012_seller_smoke/`；ledger `Drive/adl2026/runs/R012_sft_seller_smoke/manifest.json`。

### GPU-h 計入方式
`BudgetLedger` 只讀 `runs/**/manifest.json` 的 `schema=adlresearch.manifest/1` 與 `gpu_h`。市場導向的 `ExperimentConfig` 要求 variants／phase／item_list，不適用 SFT；最小做法：notebook 最後直接組一個 dict，用 `adlresearch.manifest` 的 `git_state`／`package_versions`／`detect_gpu`／`write_manifest` 寫出（欄位同 `build_manifest`，另加 `kind:"sft"` 與 `sft`／`vllm_check` 摘要），不改 `adlresearch/`，`training/` 不 import 它。`gpu_h` ＝ 本 notebook session 牆鐘時間（含安裝、下載、vLLM）× 1 GPU，並累加同 run id 先前 session。`metadata.json` 的 `gpu_h` 僅為訓練程序牆鐘時間（含模型載入），較小，僅供參考。

### metadata.json 欄位
`schema(adlsft.metadata/1), role, mode, data_hash（preprocess stats 的 data_hash）, data_files（train/val 檔路徑＋sha256）, config_hash, config（完整 RunSpec）, git_commit, steps, val_loss{history,initial,final}, hardware{python,torch,cuda,gpu,gpu_mem_gb,transformers,peft,…}, wall_time_s, gpu_h, safetensors_sha256, peak_mem_gb, tokens_per_s, kernels, adapter_check, plan（樣本／step 數）, tokens_trained, written_at`。

### 測試指令
```
C:\Users\maurice\AppData\Local\Programs\Python\Python312\python -m pytest training/tests/test_sft.py   # 44 passed
C:\Users\maurice\AppData\Local\Programs\Python\Python312\python -m pytest                              # 全 repo：179 passed
```
本機未下載 Qwen、未訓練、未跑 vLLM；覆蓋範圍：config 拒絕規則、adapter 檢查（example_student 與造壞的 adapter、對照官方 check_lora）、planning、chunked CE（CPU torch）、dry-run 進入點、metadata 寫入、vLLM 判定邏輯（純函式）、prefix check（假 tokenizer）。

### 未解問題／風險（皆需 Colab 才能確認）
1. **未在真模型上驗證的假設**：`inner.model(...).last_hidden_state` 與 `get_output_embeddings().weight` 能取得 Qwen3.5 的 backbone／head（`[ce-check]` 會在啟動時攔截不一致）；`AutoModelForCausalLM` 載入後 LoRA 鍵名為 `model.layers.*`（`adapter_check` 兩種命名都接受；vLLM 檢查含改名）；target 名稱 `q/k/v/o/gate/up/down_proj` 是否也涵蓋 linear-attention 層（其投影名稱可能不同，例如 `in_proj_*`／`out_proj`——那些層就沒有 LoRA，仍合規但容量較小；R012 的 `adapter_check.json` 的 `info.n_layers／modules` 可看實際涵蓋，若要擴充 target 需使用者決定）。
2. kernel 安裝（`causal-conv1d` 需編譯）在 Colab 上可能失敗或很久；失敗時 smoke 的 tokens/s 反映的是 fallback 速度。
3. `transformers` 5.x 的 `from_pretrained(dtype=)`、`gradient_checkpointing_enable`／`enable_input_require_grads` 與 hybrid 模型的相容性未實測。
4. 07 的 prefix 問題（open question 2）由 Gate 1 判定；若 `PrefixMismatch`，需改 `preprocess.py`（本 ticket 未動）。
5. vLLM 檢查門檻（8 prompts、parse rate ≥50%）是我設的；30 step 的 adapter 可能尚未穩定輸出 tool call，若因此失敗請使用者決定是否調整門檻，而非直接放行。
6. `training/README.md`（提交用模板）尚未填寫，不屬本 ticket。
7. 未做 `/code-review` 與 commit（任務指示不 commit）。
