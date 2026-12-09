# Colab 執行手冊（Round 1）

所有正式實驗都在 Colab 上跑。Notebook 只負責設定參數、clone 指定的 commit、安裝套件、呼叫 repo 內的指令，以及讀寫 Google Drive，所有邏輯都在 repo 裡。輸出一律寫到 Drive 的 `MyDrive/adl2026/`。

| 步驟 | Notebook | Runtime | GPU-h | Tracker |
|---|---|---|---|---|
| 1 | `00_data_audit.ipynb` | CPU | 0 | R002 |
| 2 | `01_eval_market.ipynb`，`MODE="mock"` | CPU | 0 | 安裝路徑 smoke |
| 3 | `01_eval_market.ipynb`，`MODE="gpu"`，R010 | GPU（A100 建議） | ≤ 1.0 | M1a seller |
| 4 | `01_eval_market.ipynb`，`MODE="gpu"`，R011 | GPU | ≤ 0.6 | M1a buyer |

M1b（R012，SFT smoke）用 `02_sft.ipynb`，見下方第 5 節；它只是呼叫 `python -m adlresearch.sft_run`，實驗室 3090 跑的是同一個指令（見 `LAB_3090_RUNBOOK.md` 第 2 節）。

## 0. 前置

1. 要評估的 commit 必須已經推到 GitHub（`maurice1117/2026-ADL-Final-Release`，public，Colab 不需要 token）。
2. 打開 notebook 的方法：
   `https://colab.research.google.com/github/maurice1117/2026-ADL-Final-Release/blob/round1-research-infra/notebooks/<notebook>.ipynb`
3. 每個 notebook 的第一個 code cell 都要填兩個值：
   - `REPO_URL = "https://github.com/maurice1117/2026-ADL-Final-Release.git"`
   - `COMMIT = "<完整 sha>"`：用本機 `git rev-parse HEAD` 查（pin sha，不要填分支名稱，這樣才能重現）。
4. 第一次執行時，Colab 會要求授權掛載 Drive。

## 1. R002：官方資料稽核（CPU）

1. 開啟 `notebooks/00_data_audit.ipynb`，Runtime → Change runtime type → **CPU**。
2. 填好 `REPO_URL` 和 `COMMIT`。建議先設 `MAX_RECORDS = "50"` 跑一次 pilot，確認流程沒問題，再改回 `""` 跑全量。
3. Runtime → Run all。
4. 輸出位置：`MyDrive/adl2026/reports/R002/`，裡面有 `data_audit.md`、`data_audit.json`、`git_commit.txt`。資料快取在 `MyDrive/adl2026/cache/`，下次不用重新下載。
5. 把 `data_audit.md` 和 `data_audit.json` 帶回來（放進 repo 的 `runs/R002/` 或直接貼給 Claude）。根據結果要決定 ticket 07 的三個問題：
   - 有些訊息標了 `train:false`，loss mask 要不要遵守這個標記？
   - `reasoning_content` 怎麼處理（評估時 thinking 是關閉的）？
   - 帶有舊規則（12 turns、$150）和 persona 段落的 system prompt 要保留還是替換？

   這次稽核也會告訴你 `qwen3_coder` 格式不相符的比例、token P95 和最大值（決定 SFT 的 max_len），以及 `id` 前綴能不能用來分出 episode。

## 2. 01 notebook 的 mock smoke（CPU，0 GPU-h）

目的：先用免費的 CPU 確認 Colab 上的安裝、Drive 連結、座位閘門、manifest 都正常，再花 GPU。

1. 開啟 `notebooks/01_eval_market.ipynb`，runtime 選 **CPU**。
2. 參數設定：
   ```python
   MODE = "mock"
   CONFIG = "experiments/R010_seller.yaml"
   EXPECT_STUDENTS = 3          # M1a 是 3 個 B0，不是 12
   RESUME = False
   ```
3. Run all。應該會看到 `seats OK: 2 markets/1 economy`，接著跑完 mock 市場。
4. 跑完後到 Drive 刪掉 `MyDrive/adl2026/runs/R010/`。mock run 的 manifest 跟正式 run 同名，不刪的話步驟 3 會因為「已有 manifest」而拒絕。

## 3–4. M1a：R010（seller）與 R011（buyer）

> 這一步會花 GPU-h（兩個合計預算 1.6 GPU-h，上限 25 GPU-h 由帳本管控）。

1. Runtime 選 **GPU**（建議 A100；L4 24GB 可能因 KV cache 不足而需要排隊，見 EXPERIMENT_PLAN §6.1）。
2. 參數設定：
   ```python
   MODE = "gpu"
   CONFIG = "experiments/R010_seller.yaml"   # 跑完後改成 experiments/R011_buyer.yaml 再跑一次
   EXPECT_STUDENTS = 3
   RESUME = False
   ```
3. Run all。流程如下：
   - 先印出帳本的剩餘額度。
   - 閘門 cell 檢查預算、凍結 hash、holdout、座位，任何一項沒過就停，不會啟動 vLLM。
   - 執行 cell 啟動 vLLM 開始跑。manifest 在啟動前就先寫一次，之後每 60 秒更新。
   - 最後一個 cell 自動跑 analyzer，輸出到 `runs/<run_id>/analysis/`。
4. **斷線怎麼辦**：重新連線後設 `RESUME = True`，再 Run all。指令會從 manifest 找到引擎的資料夾接著跑，GPU 時數會加總（上次斷線那一段會標成 `lost`，時數照算）。
5. **M1 → M2 的 gate（要自己看）**：
   - 每個市場的實際時間超過 40 分鐘 → 先停下來，回報後重新估預算。
   - B0 的 `no_call` 比例超過 20% → 格式是第一瓶頸，要在報告中標明。
6. 帶回來的東西：Drive 上的 `runs/R010/` 和 `runs/R011/` 整個資料夾（或至少 `manifest.json`、`analysis/`、`scores.jsonl`、`standings.json`）。放到本機 repo 的 `runs/` 下，然後算決策數字：
   ```powershell
   python -m adlresearch.metrics runs/R010 runs/R011 --out runs/M1a_metrics
   ```

## 5. M1b：R012 SFT smoke（`02_sft.ipynb`，GPU）

> 花 GPU-h：smoke 預設宣告 1.0 GPU-h，超過帳本剩餘額度會直接拒絕。

1. Runtime 選 **GPU**（A100 建議），開啟 `notebooks/02_sft.ipynb`，填好 `REPO_URL` 和 `COMMIT`。
2. 參數：`ROLE = "seller"`、`MODE = "smoke"`、`RUN_ID = None`（預設 R012）。`MODE = "full"` 要使用者同意，並設 `APPROVED_FULL = True` 與 `DECLARED_GPU_H`；M3 的抽樣版本請設新的 `RUN_ID`。
3. Run all。訓練 cell 實際執行的就是這一行（和實驗室的指令相同，只差路徑）：
   ```bash
   python -m adlresearch.sft_run --role seller --mode smoke --repo /content/repo --cache-dir /content/cache        --work-dir /content/drive/MyDrive/adl2026 --runs-dir /content/drive/MyDrive/adl2026/runs
   ```
   GPU-h 只由 `sft_run` 寫進 `runs/R012_sft_seller_smoke/manifest.json`，notebook 不另外記帳。
4. **斷線怎麼辦**：重新連線後再 Run all（或只重跑訓練 cell）。做完的步驟會跳過，訓練從 Drive 上的 checkpoint 接續，GPU-h 會加總。
5. 帶回來的東西：見 `LAB_3090_RUNBOOK.md` 第 3 節的 `adlresearch.sync pack`（Drive 上的 `runs/R012_sft_seller_smoke/` 與 `sft/R012_seller_smoke/`）。

## 常見問題

- **閘門 cell 報 `BudgetExceeded`**：帳本是加總 `MyDrive/adl2026/runs/**/manifest.json` 的 GPU 時數。確認那裡沒有不該算的舊 manifest；預算不夠時先回報，不要自行提高上限。
- **閘門 cell 報 `ArtifactMissing`**：config 引用的 LoRA 或 persona 不存在。M1a 只用 `agents/example_student`，正常不會遇到。
- **`already has a manifest`**：同一個 run_id 已經跑過。要接續就用 `RESUME = True`；要重跑就換一個新的 run_id，不要覆蓋原本的結果。
