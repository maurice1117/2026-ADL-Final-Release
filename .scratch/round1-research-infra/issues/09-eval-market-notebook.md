# 09: 01_eval_market Notebook

**Status:** resolved（本機可驗證項目完成；Colab mock/GPU 實跑項目待使用者執行）
**Blocked by:** 03
**平行：** Wave C，可與 04、08 同時進行
**Spec：** Colab Training Notebooks（stories 36–41）、Marketplace Evaluation Pipeline

## Objective
讓 Colab GPU 上能以一份 experiment config 完整跑一次市場評估（M1a、M4），結果與 manifest 存到 Drive，斷線可接續。

## Scope
**包含**
- 參數：experiment config 路徑、Drive 輸出根目錄、resume 目錄（可選）。
- 流程：clone 指定 commit → `pip install -e .` → 下載 TA LoRA（`scripts/download_ta_loras.py`）→ 從 Drive 取得 variant 所需的 LoRA → 檢查預算帳本（01）→ materialize + dry-run 座位檢查（03）→ 啟動 vLLM → `run_economy` → run 目錄與 manifest 寫到 Drive。
- `--resume RUN_DIR` 的接續流程。
- 結束時列印環境（GPU、driver、套件版本、commit）並把實際 GPU-h 寫入 manifest／帳本。
- 選用：執行後在 notebook 內呼叫 analyzer 產生快速摘要（若 04 已完成；否則略過，不阻擋）。

**不包含**：任何評估邏輯（全部呼叫 03／01 的介面與 TA 腳本）；訓練。

**檔案歸屬（獨占）**：`notebooks/01_eval_market`。

## Acceptance Criteria
- [ ] 以 `--mock-llm` 模式可在 Colab CPU runtime 完整跑通（不啟動 vLLM），作為無成本的 notebook 驗證。
- [ ] 在 Colab GPU 上以 M1a 設定（B0 × 3 + TA，E1，rotate off）跑完，對應 tracker R010／R011。
- [x] 預算不足時 notebook 在啟動 vLLM 前停止（CLI 閘門 cell 失敗；本機僅靜態檢查，03 已測 check_launch）。
- [ ] 人為中斷後以 resume 參數可接續完成。
- [x] Notebook 只含參數、安裝、呼叫與 Drive I/O。

## 所需讀取的文件
- `README.md`（vLLM 啟動、記憶體）、`run_local.sh`、`docs/CONFIG.md`
- `scripts/download_ta_loras.py`
- `refine-logs/EXPERIMENT_PLAN.md` §5 M1a、§6.1、§6.4–§6.5
- Ticket 01、03 的介面

## 測試及驗證方式
- Colab CPU：mock 模式完整執行。
- Colab GPU：M1a pilot（≈ 0.75–1.5 GPU-h，需使用者同意後執行）；量到的每市場時間寫入 tracker 以校正預算。

## Comments

### 實作摘要（09 完成，Colab 實跑待做）
**檔案**：`notebooks/01_eval_market.ipynb`（13 cells；nbformat 驗證通過，pytest 全套 90 passed）。未改 `adlresearch/`、TA 引擎。

**使用方式**：
1. 第一個參數 cell 先改 `REPO_URL`、`COMMIT`（佔位符，已標 TODO），再設 `MODE`（`"mock"` = CPU runtime、無 vLLM、0 GPU-h；`"gpu"` = GPU runtime，**會花 GPU-h，需使用者同意**）、`CONFIG`、`DRIVE_DIR`。
2. 流程：掛 Drive → clone 指定 commit → `pip install -e .`（mock 用 `--no-deps` + openai/pydantic/pyyaml，避免裝 vllm）→ `results/` 以 symlink 指到 Drive（引擎輸出直接落 Drive）→ 複製 Drive 的 `checkpoints/`、`personas/` → gpu 模式下載 TA LoRA → 印帳本 → 閘門 `python -m adlresearch.materialize CONFIG --dry-run-only --expect-students 12`（預算／凍結雜湊／holdout／座位，失敗即停，在 vLLM 前）→ 執行 → 環境報告。
3. mock：直接呼叫 03 的 CLI 完整 mock 跑，manifest 寫到 `DRIVE/runs/<run_id>/`。gpu：呼叫 `run_economy.py --phase P --config <materialized economy> --launch-vllm`，結束後把輸出複製到 `DRIVE/runs/<run_id>/`，用 01 的 `build_manifest/write_manifest` 寫 manifest，`gpu_h = 牆鐘秒數/3600`（中斷也記，status=`interrupted`，帳本會算入）。
4. 接續：斷線後重跑前面 cell，把 `RESUME_DIR` 設為 Drive 上的 `results/run_economy_...`（引擎印出的資料夾），會呼叫 `run_economy.py --resume`。

**驗證狀態**：JSON／nbformat 合法、程式 cell 去掉 magic 後語法可解析，cell 內無評估邏輯。未勾選：mock Colab CPU 跑通、M1a GPU 實跑（R010/R011）、人為中斷後 resume——都需 Colab。

### 未解問題
1. **03 的 CLI 只支援 mock／dry-run，沒有真實（vLLM）執行模式**。我用 notebook 內少量膠水（讀 `materialize.json`、複製結果、呼叫 01 的 manifest API）補上；建議 03 之後加 `--real` 把這段收進 CLI，notebook 才真正「只呼叫」。
2. GPU-h 以整個 cell 牆鐘時間（含 vLLM 啟動載入）估算；resume 時 manifest 的 `gpu_h` 只計本次 session，且會覆寫同 run 的前次 manifest——續跑前次累計時間會丟失。需 01 提供累加或 session 分檔的做法。
3. `run_economy.py --resume` 的 agent 資料夾要求靠重新 materialize 還原（閘門 cell 會做），未實測是否與原 run 一致。
4. mock 模式 `pip install --no-deps` 後的最小依賴（openai/pydantic/pyyaml）為推估，需在 Colab CPU 實測。
5. analyzer 的 CLI（04）尚未定，摘要 cell 僅偵測模組存在並提示。
6. 引擎輸出資料夾偵測用 `results/run_economy_*` 的最新一個。

### 追加（主 session）：未解問題 1、2、5 已處理
- 1：03 的 CLI 新增 `--real`／`--resume`，notebook 的執行 cell 只剩一行 CLI 呼叫；原本寫 manifest 的膠水 cell 已刪除（共 12 cells）。
- 2：GPU-h 改為逐 session 累加（見 03 Comments 追加段），manifest 執行中每 60 秒寫一次，斷線不再遺失時數。參數 `RESUME_DIR` 改為 `RESUME = True/False`，引擎資料夾從 manifest 讀取。閘門 cell 在續跑時也帶 `--resume`（預算排除本 run，避免重複計算）。
- 5：摘要 cell 改為呼叫 04 的 `python -m adlresearch.analyzer {RUNS_DIR}/{RUN_ID} --out .../analysis`。
- 仍待 Colab 實測：mock CPU 跑通、GPU 實跑、人為中斷後 `RESUME=True` 續跑。
