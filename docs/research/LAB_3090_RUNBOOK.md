# 實驗室 RTX 3090（Windows + WSL2）執行手冊：M1a 與 R012

Colab 搶不到 GPU 時改用實驗室的 RTX 3090（24GB）。使用者在 2026-12-08 同意這個例外：M1 的 pilot 不在 Colab 上跑（AGENTS.md 第 12 條）。

- **評估：** 官方 `configs/models.yaml` 本來就是為一張 24GB GPU 設定的，不用改任何設定。
- **訓練：** 3090 支援 bf16，和正式環境一致。
- **速度（估計）：** 推論大約是 A100 的一半到六成，訓練大約是 A100 的 1/3 到 1/4。

指令和 Colab notebook 做的事完全相同。GPU-h 一樣寫進 `runs/**/manifest.json`，3090 的時數**不計入** 25 GPU-h（那是 Colab 的上限），改按里程碑各自的上限控管（見「3090 里程碑時數上限」）。

| 步驟 | 指令 | 預估（3090） |
|---|---|---|
| R010（M1a seller，2 個市場） | `adlresearch.materialize ... --real` | 約 1–2 小時 |
| R011（M1a buyer，1 個市場） | 同上 | 約 0.5–1 小時 |
| R012（SFT smoke，seller） | `adlresearch.sft_run --mode smoke` | 約 0.5–1.5 小時 |

評估和訓練不能同時跑（vLLM 會佔滿 GPU），請一個接一個執行。

## 標準流程（Phase A 之後）

每個評估 run 都照這個順序；SFT run 把 materialize / analyzer / metrics 換成 `sft_run`（見第 2 節）。

```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.preflight --mode eval                                   # 1. 預檢：有 FAIL 就先修
python -m adlresearch.materialize experiments/<RUN>.yaml $FLAGS --dry-run-only   # 2. dry-run：預算 / hash / holdout / 座位
python -m adlresearch.materialize experiments/<RUN>.yaml $FLAGS --real           # 3. run（中斷後把 --real 換成 --resume）
python -m adlresearch.analyzer runs/<RUN> --out runs/<RUN>/analysis              # 4. analyzer
python -m adlresearch.metrics runs/<RUN> --out runs/<METRICS_DIR>                # 5. metrics（主判定＝raw 美元差 >= $20 且 CI 不含 0）
python -m adlresearch.report --metrics runs/<METRICS_DIR>                        # 6. report：狀態 / GPU-h / 失敗分布 / 判定 / gate / 帳本
python -m adlresearch.sync pack runs/<RUN> runs/<METRICS_DIR> --out ~/adl_return.tar.gz   # 7. 打包帶回本機
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"; cp ~/adl_return.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return.tar.gz   # 8. 複製到桌面（AGENTS.md 第 14 條）
```
- 預檢可以加這次啟動專用的檢查（不寫 manifest、不記時數），有 FAIL 就不要啟動：
  `python -m adlresearch.preflight --mode eval --sha <完整 sha> --run <RUN> --expect new|resume --milestone <M> --budget-gpu-h <宣告值> --smoke`
  - `sha`：HEAD 是否等於指令清單寫的 commit。`run_state`：`--expect new` 但 `runs/` 已有這個 run 的 manifest → 改用 `--resume`；`--expect resume` 但找不到 → 檢查 `--runs-dir`。
  - `budget`：宣告值＋這個 milestone 已用時數 vs `experiments/lab_caps.yaml`，用的是 run 模組同一個帳本（resume 不重複算自己）。`--budget-gpu-h` 要和執行指令的旗標同一個數字。
  - `cuda_smoke`（`--smoke`）：GPU 上一次 512×512 的 forward＋backward，幾秒。`dist_info`：同一個套件有兩份 `*.dist-info` 就 FAIL（見「常見問題」）。
- 交給實驗室之前，本機先對整份指令清單跑 `python -m adlresearch.lab_lint <檔案> --sha <完整 sha> --milestone <M>`（規則見 `.claude/skills/lab-run/SKILL.md` §3）。
- `FLAGS` 同第 1 節。`report` 可加 `--tracker-out PATH` 產生由 artifacts 生成的 tracker 事實視圖（不會覆寫手寫檔案）。
- 本機收到後：`python -m adlresearch.sync unpack adl_return.tar.gz --runs-dir runs`，再跑一次 `report`。

## 0. 一次性準備

### Windows 端（PowerShell）
1. **驅動要夠新：** `pyproject.toml` 釘的 torch 2.11 使用 CUDA 13，需要 NVIDIA 驅動 **580 以上**。用 `nvidia-smi` 看右上角的 Driver Version，不夠新就到 NVIDIA 官網更新 Windows 驅動。**WSL 裡面不要另外裝 Linux 驅動。**
2. **安裝 WSL2 和 Ubuntu**（需要系統管理員權限）：
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
3. **調高 WSL 的記憶體上限：** WSL 預設只能用一半的 RAM，載入模型和 vLLM 至少需要約 24GB。在 `%UserProfile%\.wslconfig` 寫入以下內容，然後執行 `wsl --shutdown` 重新啟動：
   ```
   [wsl2]
   memory=32GB
   ```
4. **顯示輸出：** 如果 3090 同時接螢幕，桌面會佔用一些顯存。vLLM 啟動時要先預留 24GB 的 85%（約 20.4GB），所以跑之前用 `nvidia-smi` 確認已用顯存低於約 3GB，並關掉瀏覽器、遊戲等會用 GPU 的程式。

### WSL（Ubuntu）端
```bash
nvidia-smi                       # 要看得到 RTX 3090；看不到就是 Windows 驅動有問題
sudo apt update && sudo apt install -y git python3.12-venv build-essential tmux
cd ~ && git clone https://github.com/maurice1117/2026-ADL-Final-Release.git adl && cd adl
git checkout <COMMIT>            # 用本手冊所在的 commit 或之後的；pin 完整 sha
python3.12 -m venv .venv && source .venv/bin/activate
pip install -U pip setuptools wheel ninja && pip install -e .   # vllm 0.25.1、torch、transformers、peft（數 GB）
# CUDA toolkit 13.0（只裝 toolkit、不裝驅動）：vLLM 的 FlashInfer 取樣 kernel 和 causal-conv1d 都要用 nvcc 現場編譯，
# 沒裝會出現 "Could not find nvcc"，vLLM 15 分鐘內起不來
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update && sudo apt-get install -y cuda-toolkit-13-0
echo 'export CUDA_HOME=/usr/local/cuda' >> ~/.bashrc && echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
source ~/.bashrc && nvcc --version                  # 應顯示 release 13.0
# Qwen3.5 linear attention kernel（建議裝；causal-conv1d 需要 CUDA toolkit 編譯，失敗只會變慢）
pip install flash-linear-attention && pip install causal-conv1d --no-build-isolation || echo "kernel 安裝失敗：訓練會走慢速路徑"   # causal-conv1d 編譯約 10–30 分鐘
python scripts/download_ta_loras.py              # M1a 需要 TA 的 LoRA
```
- repo 一定要放在 WSL 自己的檔案系統（`~/adl`），不要放在 `/mnt/c/...`，否則 I/O 會非常慢。
- 長時間的工作都放在 `tmux` 裡跑（`tmux new -s adl`；離開按 `Ctrl-b d`，回來用 `tmux attach -t adl`），這樣關掉終端機也不會中斷。

## 1. M1a：R010（seller）與 R011（buyer）

```bash
cd ~/adl && source .venv/bin/activate
FLAGS="--expect-students 3 --repeats 1 --opponents ta --runs-dir runs"

# 預檢：一次列出所有環境問題（PASS / WARN / FAIL；有 FAIL 就先修，不要開跑）
python -m adlresearch.preflight --mode eval

# 閘門：檢查預算、凍結 hash、holdout、座位，不會啟動 vLLM（應該看到 seats OK: 2 markets/1 economy）
python -m adlresearch.materialize experiments/R010_seller.yaml $FLAGS --dry-run-only
# 正式執行（會啟動 vLLM；manifest 每 60 秒更新一次）
python -m adlresearch.materialize experiments/R010_seller.yaml $FLAGS --real
python -m adlresearch.analyzer runs/R010 --out runs/R010/analysis

# buyer：同樣三行，把 R010_seller 換成 R011_buyer
python -m adlresearch.materialize experiments/R011_buyer.yaml $FLAGS --dry-run-only
python -m adlresearch.materialize experiments/R011_buyer.yaml $FLAGS --real
python -m adlresearch.analyzer runs/R011 --out runs/R011/analysis

python -m adlresearch.metrics runs/R010 runs/R011 --out runs/M1a_metrics
```
- **中斷（當機、重開機、Ctrl-C）：** 把 `--real` 換成 `--resume` 再執行一次。中斷前那一段會標成 `lost`，時數照算。
- **vLLM 沒啟動成功就失敗：** 引擎還沒寫出自己的 run 資料夾，`--resume` 會自動重新啟動引擎，之前的時數照算。先看 `results/run_economy_*/vllm/vllm_base_0.log` 修好原因再 `--resume`。
- **Gate（要自己看）：** 每個市場的實際時間超過 40 分鐘，就停下來回報。3090 比較慢，比 A100 更容易碰到。B0 的 `no_call` 超過 20%，代表格式是第一個瓶頸。

## 2. R012：SFT smoke（seller，30 step）

```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.preflight --mode sft     # 預檢；有 FAIL 就先修
python -m adlresearch.sft_run --role seller --mode smoke --cache-dir ~/adl_cache --work-dir ~/adl_work
```
`02_sft.ipynb` 呼叫的就是這同一個指令（Colab 與 3090 只差路徑；GPU-h 只由 `sft_run` 寫入 manifest）。流程：`download.sh` → **Gate 1** prefix 檢查（約 50 個樣本，有任何 `PrefixMismatch` 就停）→ 預處理（真 tokenizer，取前 400 筆記錄）→ `sft.train` → adapter 檢查（我們自己的檢查加官方 `check_lora`）→ **Gate 2** vLLM 載入測試。
- 宣告預算預設 1.0 GPU-h，超過剩餘額度會直接拒絕。
- `--run-id R040`：覆寫預設的 Run ID（預設 smoke → R012、full seller → R030、full buyer → R031），M3 的抽樣版本用新 ID。已有其他目錄用同一個 ID、或該 run 已 completed 都會拒絕。
- **中斷：** 執行同一行指令即可。已完成的步驟會跳過，訓練會從 checkpoint 接續，GPU-h 會累加。
- 訓練一開始會印出 `[kernels]`（fast path 有沒有啟用）和 `[ce-check]`（chunked CE 和模型自己算的 loss 是否一致），請記下來。

## 3. 帶回來的東西

結果不要 commit 進 repo，`runs/` 只是本機的工作資料夾。用 `adlresearch.sync` 只打包白名單內的小檔（manifest、analysis、scores、standings、summary、metrics 輸出、SFT 的 metadata / adapter_check / train_log / vllm_check / sft_run.log），附 SHA256SUMS；單檔超過 50 MB 會被排除並列出，**adapter 權重不會被打包**。

```bash
# 實驗室機器（WSL）
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R010 runs/R011 runs/M1a_metrics runs/R012_sft_seller_smoke \n    ~/adl_work/sft/R012_seller_smoke --out ~/adl_return.tar.gz        # 要 transcript 再加 --include-transcripts
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"; cp ~/adl_return.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return.tar.gz   # 複製到桌面
# 用隨身碟、雲端硬碟或 scp 帶回本機，然後在本機 repo：
python -m adlresearch.sync unpack adl_return.tar.gz --runs-dir runs
```
- `unpack` 會先驗證路徑（拒絕 `..`、絕對路徑、連結）與 checksum；被竄改就整包拒絕。本機已有 `written_at` 較晚的 manifest 時也會拒絕覆寫。
- 另外存一份 `nvidia-smi` 的輸出和 `pip list | grep -E "vllm|torch|transformers|peft|flash|causal"`（不在 sync 白名單內，手動附上）。

## 4. Round 2：R042（pilot）→ gate → R043（main），B0 vs B1，buyer

設計與 gate 見 `refine-logs/EXPERIMENT_PLAN.md` 文末「Round 2 修訂」§3、§5、§6。configs：`experiments/R042_buyer_pilot.yaml`（E1，2 個市場，上限 2.5 h，里程碑 M4-pilot）；`R043a_buyer_main_E2.yaml`、`R043b_buyer_main_E3.yaml`（各 8 個市場、宣告 8 h，里程碑 M4-main，合計 = 上限 16 h）。`materialize` 一份 config 只能放一個 item list，所以 E2、E3 各一份。座位：B0 × 3 + B1 × 3 + TA 錨點 3 + 補位 1 = 每個 economy 一個 10 buyer 市場（= 1 個 block），`rotate: false`。

### 4.1 persona 登記（使用者寫好 `personas/strategy_v1_buyer.md`、確認 ≤ 8,000 字元之後，只做一次）
```bash
python -m adlresearch.registry register strategy_v1_buyer personas/strategy_v1_buyer.md --kind persona
git add personas/strategy_v1_buyer.md experiments/frozen_registry.json && git commit -m "Freeze strategy_v1_buyer"
```
- 登記後凍結：`personas/` 底下的 persona 沒登記，或登記後被改動，`check_launch` 都拒絕（`--dry-run-only` 就會看到 `FAILED`）。要改就用新名字（v2）重新登記，不能覆寫舊的。
- `lab_caps.yaml` 的 `M4-pilot: 2.5`、`M4-main: 16.0` 由使用者維護；改上限前先回報。

### 4.1a R044（M2-diag：離線單步診斷，R042 之前；≤ 1.0 h，含 vLLM 啟動與失敗重跑）

用 R011 的 E1 紀錄，比較 5 個 persona（B0、P-AB、P-AB′、P-A、P-B）在同一批回合上的單步決策，依計畫 §11.4 選出 v1。不是市場實驗，不是確認性證據。規格見 `refine-logs/EXPERIMENT_PLAN.md` Round 2 修訂 §11；工具是 `adlresearch/diag.py`。

**前置**
- 候選 persona 由使用者撰寫並審閱後定稿（只寫機制、不寫 E1 的商品或價格；≤ 8,000 字元）。檔名建議 `personas/diag_p_ab.md`、`diag_p_ab_prime.md`、`diag_p_a.md`、`diag_p_b.md`。
- `runs/R011/markets/*/events.jsonl` 與 `agents.jsonl` 在這台機器上（R011 在實驗室跑的，通常已經在；沒有就把 R011 的 `markets/` 帶過來）。
- `experiments/lab_caps.yaml` 已有 `M2-diag: 1.0`（使用者已設定；程式不會改）。

**1. persona 登記（每個候選一次；登記後不能改，要改就用新名字）**
```bash
cd ~/adl && source .venv/bin/activate
for N in diag_p_ab diag_p_ab_prime diag_p_a diag_p_b; do
  python -m adlresearch.registry register $N personas/$N.md --kind persona
done
git add personas/diag_p_*.md experiments/frozen_registry.json && git commit -m "Freeze R044 candidate personas"
```
- B0 用官方範例那一句：`agents/example_student/buyer/persona_1.md`（不在 `personas/` 底下，不用登記，但會記 hash）。
- 未登記、或登記後被改過的 `personas/` 檔案，`diag` 一律拒絕（dry-run 也一樣）。

**2. dry-run（不碰 GPU、不呼叫模型；先做）**
```bash
python -m adlresearch.diag --source-run runs/R011 --dry-run   --persona B0=agents/example_student/buyer/persona_1.md   --persona P-AB=personas/diag_p_ab.md --persona "P-AB'=personas/diag_p_ab_prime.md"   --persona P-A=personas/diag_p_a.md --persona P-B=personas/diag_p_b.md
```
- 應見：`sampled 100 turns`、`message count matches ... 100/100`、`launch gate OK: 5 persona(s)`、`planned generations = 1500`。
- R011 只有 11 個「沒有正值候選」的回合（計畫要 20）：工具取全部 11 個，正例補到 89，總數仍是 100；這會寫進 `deviations`。
- 寫出 `runs/R044/samples.jsonl`（固定 seed 0，每個 persona 用同一批回合）、`dryrun.json`、`example_prompt.json`（看第一個回合、第一個 persona 的完整 prompt）。**dry-run 不寫 manifest，不花時數。**

**3. 啟動 vLLM（與市場相同設定：thinking 由 client 端關閉、`qwen3_coder` parser）**
```bash
tmux new -s r044
vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85   --max-model-len 64000 --enable-auto-tool-choice --tool-call-parser qwen3_coder   --language-model-only --reasoning-parser qwen3 --max-num-seqs 64
```
- 不載 LoRA：R011 的 B0 是 identity LoRA，等於 base 權重。看到 `Application startup complete` 後，另開一個 tmux 視窗跑下一步；`curl localhost:8000/v1/models` 應列出 `Qwen/Qwen3.5-4B`。

**4. 正式執行（約 15–30 分鐘；1,500 次單步生成）**
```bash
python -m adlresearch.diag --source-run runs/R011   --persona B0=agents/example_student/buyer/persona_1.md   --persona P-AB=personas/diag_p_ab.md --persona "P-AB'=personas/diag_p_ab_prime.md"   --persona P-A=personas/diag_p_a.md --persona P-B=personas/diag_p_b.md
```
- 開跑前會依 3090 帳本檢查 M2-diag：已用 + 宣告（預設 1.0 h）≤ 上限，否則拒絕。`--vllm-startup-min`（預設 10）把 vLLM 啟動時間算進 `gpu_h`；超過 1.0 h 時工具自己停下，不再發新請求。
- manifest 每 60 秒更新；逐筆生成寫進 `runs/R044/generations.jsonl`。連續 10 次呼叫失敗（vLLM 掛了）會停下並把 manifest 標成 `failed`。
- 中斷或失敗：`--resume`（只補沒做完的生成；時數照算，要看帳本還剩多少）。
- 結果：`runs/R044/summary.md`（各 persona 的 V／D／R／W／N、與 B0 的 R 差與 95% CI、§11.4 gate 與選定的 v1、分離檢查、偏差）與 `summary.json`。

**5. 帶回本機**
```bash
python -m adlresearch.sync pack runs/R044 --out ~/adl_return_r044.tar.gz        # manifest.json + summary.json（帳本用）
tar czf ~/adl_return_r044_files.tar.gz -C runs R044                              # 另外帶 generations.jsonl、samples.jsonl、summary.md
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"; cp ~/adl_return_r044{,_files}.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r044{,_files}.tar.gz   # 兩個檔都複製到桌面
```
- 本機：`python -m adlresearch.sync unpack adl_return_r044.tar.gz --runs-dir runs`；第二個 tar 解到 `runs/` 即可（內容相同的檔案會覆寫）。
- **判讀不自動放行：** gate 全不過 → 依診斷修改候選文字（新名字、重新登記）重跑一次（同一個 1.0 h 上限內；要先確認帳本還剩多少，必要時回報使用者）；仍不過 → 停下回報，不進 R042。選定 v1 之後，R020 把它存成 `personas/strategy_v1_buyer.md` 並登記（§4.1），才可啟動 R042。

### 4.1b R044b（M2-diag-b：context interference 探索性診斷；≤ 2.0 h，含 vLLM 啟動與失敗重跑）

**探索性、看過 R044 後提出、不改變 §11.4；不設 gate，不啟動 R042。** 用 R011 的同一批 100 個回合，改變「送給模型的歷史」來找出 R044 失敗的機制（規格：`refine-logs/EXPERIMENT_PLAN.md` Round 2 修訂 §11.6；工具：`adlresearch/diag_ctx.py`）。正式作業不允許修改歷史管理，所以這些條件只是機制探針，不是可部署的架構。

| 條件 | 對話內容 | 回合 | 生成數 |
|---|---|---|---|
| C0 | 完整歷史（沿用 R044 的 900 筆，不重跑） | 100 | 0 |
| C0-drift | 完整歷史，只跑 B0、k = 0（環境檢查，先跑） | 100 | 100 |
| C1 | 歷史 assistant 推理文字清空（保留工具呼叫含 `private_state`） | 32 | 288 |
| C2 | 不帶歷史 | 100 | 900 |
| C3 | 過去 observation 換成 `[past observation omitted]` | 100 | 900 |

**前置**
- 本機已有 `runs/R011`（來源）與 `runs/R044`（C0 的 `manifest.json`、`generations.jsonl`、`samples.jsonl`）；實驗室機器也要有這兩個目錄。
- `experiments/lab_caps.yaml` 已有 `M2-diag-b: 2.0`（使用者 2026-12-10 設定，程式不改）。
- persona 檔案與 R044 相同（B0 = `agents/example_student/buyer/persona_1.md`、`personas/diag_p_ab.md`、`personas/diag_p_ab_prime.md`）；不給 `--persona` 時，工具直接用 R044 manifest 記錄的路徑，hash 必須與 R044 相同，否則拒絕。
- 其他 persona（P-A、P-B）不在本輪；`--persona` 只接受 B0、P-AB、P-AB′。

**1. dry-run（不碰 GPU、不呼叫模型；先做）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.diag_ctx --dry-run
```
- 應見：`C0 imported ... 900 rows`、`samples hash sha256:d104a908…`（必須等於 R044）、`C1 turns 32 (sources {'B0': 32})`、`planned generations C0-drift 100, C1 288, C2 900, C3 900 (total 2188)`，以及各條件的平均 prompt 字元數（C2 約為 C0 的 51%、C3 約 62%）。
- 寫出 `runs/R044b/samples.jsonl`、`c1_turns.json`、`dryrun.json`。**dry-run 不寫 manifest，不花時數。** 任何一項 hash 或參數不符，工具會拒絕並說明哪一項。

**2. 啟動 vLLM（與 R044 完全相同的指令；不要加 prefix caching 相關參數）**
```bash
tmux new -s r044b
vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85   --max-model-len 64000 --enable-auto-tool-choice --tool-call-parser qwen3_coder   --language-model-only --reasoning-parser qwen3 --max-num-seqs 64
```
- 看到 `Application startup complete` 後另開一個 tmux 視窗。下面每個 `--vllm-cmd` 都要把**實際使用的啟動指令**原樣貼進去（寫進 manifest，用來確認沒有新增 prefix caching）；含 `--enable-prefix-caching` 時工具會警告。

**3. drift 階段（C0-drift：B0、k = 0、100 次，約 5 分鐘）**
```bash
python -m adlresearch.diag_ctx --stage drift --vllm-cmd "vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 --max-model-len 64000 --enable-auto-tool-choice --tool-call-parser qwen3_coder --language-model-only --reasoning-parser qwen3 --max-num-seqs 64"
```
- 跑完立即判定並寫 `runs/R044b/drift.json`（§11.6.4，四項全部成立才通過）：
  1. 每個回合的 `input_tokens` 與 R044 B0 k = 0 相同（100/100）；
  2. 動作一致率（工具 + 商品 + 賣家）≥ 0.43；
  3. V、D、R 的配對差（回合 bootstrap 2000 次）95% CI 都含 0；
  4. 基礎設施失敗 0。
- 工具印出每一項的數值與通過與否；**未通過時結束碼為 2，不要執行 main 階段**，回報哪一項沒過。是否改成在同一個 session 重跑完整 C0（900 筆，約 +0.45 h）由使用者決定。

**4. main 階段（C1 288、C2 900、C3 900；約 65–70 分鐘）**
```bash
python -m adlresearch.diag_ctx --stage main --vllm-startup-min 0 --vllm-cmd "<同上>"
```
- 沒有 `drift.json` 或判定未通過時，工具拒絕執行。drift 與 main 若在同一個 vLLM session 內連續執行，main 的 `--vllm-startup-min` 用 0（啟動時間只記一次）；vLLM 重啟過就用預設值 10。
- 開跑前依 3090 帳本檢查 `M2-diag-b`（已用 + 宣告的 `--budget-gpu-h`，預設 2.0 ≤ 上限）。用量達到 2.0 h（含啟動）、連續 10 次基礎設施失敗、或手動中斷，工具會停下並把 manifest 標成 `failed`／`interrupted`。
- 中斷後用 `--resume --stage main` 續跑（只補沒做完的）；vLLM 沒重啟就加 `--vllm-startup-min 0`。已達上限或沒有東西可跑時，工具不新增 session、不記啟動時間。
- 跑完自動分析，寫 `summary.json`、`summary.md`。

**5. 分析（CPU，可重跑）與帶回本機**
```bash
python -m adlresearch.diag_ctx analyze runs/R044b          # summary.json / summary.md
python -m adlresearch.diag_ctx analyze runs/R044           # runs/R044/context_sources.json（R044 失敗分析的正式版）
python -m adlresearch.sync pack runs/R044b --out ~/adl_return_r044b.tar.gz          # manifest.json + summary.json（帳本用）
tar czf ~/adl_return_r044b_files.tar.gz -C runs R044b                                # generations、samples、drift.json、summary.md
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"; cp ~/adl_return_r044b{,_files}.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r044b{,_files}.tar.gz   # 兩個檔都複製到桌面
```
- 本機：`python -m adlresearch.sync unpack adl_return_r044b.tar.gz --runs-dir runs`；第二個 tar 解到 `runs/`。
- `summary.md` 開頭固定寫明「探索性、看過 R044 後提出、不改變 §11.4」，列出 A1–A4 及所有比較（不挑選）、錯誤分類、token、描述性分組與 §11.6.6 的解讀限制（長度混淆、格式示範、殘留過期資訊、沒有顯著效果不代表 persona 無效）。
- **判讀不自動放行：** 任何結果都不改變 §11.4 對 R044 的判定，也不能單獨啟動 R042；要改變 R042 的前提，必須另外修訂計畫並由使用者核准。

### 4.2 R042（pilot，≈ 2.5 h 內）
```bash
cd ~/adl && source .venv/bin/activate
FLAGS="--expect-students 6 --repeats 2 --opponents ta --runs-dir runs"
python -m adlresearch.preflight --mode eval                                       # 有 FAIL 就先修
python -m adlresearch.materialize experiments/R042_buyer_pilot.yaml $FLAGS --dry-run-only   # 應見 seats OK: 2 markets/2 economy
python -m adlresearch.materialize experiments/R042_buyer_pilot.yaml $FLAGS --real           # 中斷後改 --resume
python -m adlresearch.analyzer runs/R042 --out runs/R042/analysis
python -m adlresearch.metrics runs/R042 --out runs/M4pilot_metrics
python -m adlresearch.report --metrics runs/M4pilot_metrics                       # 看 3090 帳：M4-pilot 已用 / 2.5
python -m adlresearch.sync pack runs/R042 runs/M4pilot_metrics --out ~/adl_return_r042.tar.gz
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"; cp ~/adl_return_r042.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r042.tar.gz   # 複製到桌面
```
- 預算：3090 上 `--real` 走 M4-pilot 的上限（已用 + 宣告 ≤ 2.5），超過就拒絕；report 的帳本分成「Colab 25 GPU-h」與「3090 各里程碑」兩段。

### 4.3 Gate（人工判讀，不自動放行）
- 帶回本機 `sync unpack` 後再跑 `report`，對照計畫 §6：B1 no_call ≤ 20%；B1 的 M_dup 或 M_miss 在 2 個市場中至少有一個低於 B0；每市場時間。
- No-Go：persona 至多修訂一次（v2，需重新登記、重跑 pilot，再 ≤ 2.5 h，要使用者核准）。Go：用 pilot 的 σ_B1 重算 block 數，> 20 個就停下回報。**使用者決定是否進 R043。**

### 4.4 R043（main，確認性；pilot 通過且使用者核准後）
```bash
FLAGS="--expect-students 6 --repeats 8 --opponents ta --runs-dir runs"
for R in R043a_buyer_main_E2 R043b_buyer_main_E3; do
  python -m adlresearch.materialize experiments/$R.yaml $FLAGS --dry-run-only         # 應見 seats OK: 8 markets/8 economy
done
python -m adlresearch.materialize experiments/R043a_buyer_main_E2.yaml $FLAGS --real
python -m adlresearch.materialize experiments/R043b_buyer_main_E3.yaml $FLAGS --real
python -m adlresearch.analyzer runs/R043a --out runs/R043a/analysis
python -m adlresearch.analyzer runs/R043b --out runs/R043b/analysis
python -m adlresearch.metrics runs/R043a runs/R043b --out runs/M4main_metrics        # 16 個 block 合併判定
python -m adlresearch.report --metrics runs/M4main_metrics
python -m adlresearch.sync pack runs/R043a runs/R043b runs/M4main_metrics --out ~/adl_return_r043.tar.gz
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"; cp ~/adl_return_r043.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r043.tar.gz   # 複製到桌面
```
- 兩個 run 共用 M4-main 的 16 h 上限（第二個開跑前，帳本會扣掉第一個實際用掉的時數）。完成後只分析、不迭代；不得改 persona 或判定標準。
- **不要碰 H1–H3**（holdout，`allow_holdout` 維持 false）。

## 本機測試（CPU，不裝 vllm / torch）

在沒有 GPU 的機器（例如 Windows 本機）跑 `tests/` 與 `training/tests/`，一行指令（Git Bash，在 repo 根目錄）：

```bash
uv venv .venv-cpu --python 3.11 && uv pip install --python .venv-cpu/Scripts/python.exe pytest pydantic pyyaml openai && uv pip install --python .venv-cpu/Scripts/python.exe -e . --no-deps && .venv-cpu/Scripts/python.exe -m pytest
```
- `.venv-cpu` 已被 `.gitignore`（`.venv*/`）忽略。Linux / WSL 把 `Scripts/python.exe` 換成 `bin/python`。
- 不會下載 vllm、torch 或模型權重。需要 torch 的測試（`training/tests/test_sft.py` 的 chunked CE 對照）以 `pytest.importorskip` 自動 skip，不是失敗。
- 已建好環境後，只要 `.venv-cpu/Scripts/python.exe -m pytest`（約 80 秒）。

## 3090 里程碑時數上限
- 上限寫在 `experiments/lab_caps.yaml` 的 `milestones:`（目前 `M2-diag: 1.0`、`M4-pilot: 2.5`、`M4-main: 16.0`），**只有使用者可以修改**；程式不會自行設定或提高。
- 判定：manifest 的 `gpu_model` 含 "3090" 即為 3090 帳；其餘（Colab 或未標示）計入 25 GPU-h。
- `materialize --real/--resume` 與 `sft_run` 開跑前會依偵測到的 GPU 選帳本：3090 → 該 config 的 `milestone` 已用時數 + 宣告 ≤ 上限，否則拒絕。
- 若 milestone 沒有列在檔案裡，一樣拒絕並要求使用者補上（例如 sft smoke 是 `M1b`、full 是 `M3`）。
- 兩本帳的數字：`adlresearch.budget.ledger_summary(runs_dir)`。

## 常見問題
- **vLLM 啟動失敗，訊息提到 free memory／`gpu_memory_utilization`：** 顯存被其他程式佔用，見 §0 第 4 點。
- **`Could not find nvcc`：** WSL 沒有 CUDA toolkit，見 §0。
- **`duplicate session`（tmux）：** 這個名稱的 session 已經存在，改用 `tmux attach -t <名稱>` 進去，不然後面的指令會在 tmux 外面執行。
- **`CUDA driver version is insufficient`：** Windows 驅動版本低於 580。
- **WSL 被 OOM 殺掉：** 調高 `.wslconfig` 的 `memory`。
- **桌面看不到回傳檔：** 實驗室機是 Windows 上的 WSL，`~/Desktop` 是 Linux 端資料夾，Windows 檔案總管看不到。回傳檔一律複製到 `/mnt/c/Users/oplab/Desktop`（各節的 `DESK=` 已改成這個路徑；不存在時才退回 `xdg-user-dir`）。已經放在 `~/Desktop` 的，可從檔案總管開 `\\wsl$\Ubuntu\home\oplab\Desktop`。（2026-12-13，R082）
- **`git fetch fork` 失敗（`'fork' does not appear to be a git repository`）：** 本機的 remote 叫 `fork`，實驗室機是從 fork clone 的，remote 叫 `origin`。實驗室一律 `git fetch origin`。（2026-12-13，R082）
- **preflight 顯存不足、`gpu_processes` 有一個存活很久的 `VLLM::EngineCore`：** 上一次 run 沒收乾淨的 vLLM 引擎子程序（R082 前發現一個已跑 23.5 h、佔 22 GB 的）。先 `ps -o pid,ppid,etime,cmd -p <PID>` 和 `ps -eo pid,ppid,etime,cmd | grep -Ei "vllm|adlresearch|sft|gate2"` 確認沒有其他實驗在跑，再 `kill <PID>`；不要直接 `pkill`，可能有別的 session 的 run。（2026-12-13）
- **preflight `pkg:transformers: 5.27.0 (pinned 5.22.1)` 但 `transformers.__version__` 是 5.22.1：** site-packages 同時有兩份 `transformers-*.dist-info`，preflight 讀到殘留的那份。刪掉多的那個 dist-info，再 `pip install --force-reinstall --no-deps "transformers==5.22.1"`；不要用 `pip install -e .`（會重新解析全部相依，可能動到 vllm／torch）。（2026-12-13）
- **`sft_run` 回 `no lab-3090 cap for milestone '<M>'`：** `lab_caps.yaml` 裡使用者手動加的上限行沒有 commit，實驗室 `git checkout` 別的 commit 後就消失了（R082b 前 `L1: 10.0` 因 checkout 其他 session 的 commit 而遺失）。拒絕時不寫 manifest、不記時數。每次 checkout 之後先 `grep -n "<M>:" experiments/lab_caps.yaml` 確認上限還在；不在就請使用者重新加上（只有使用者能改這個檔）。（2026-12-13，R082b）
- **preflight `gpu_processes` 有一個 `vllm serve ... --port 8000`（父程序）和它的 `VLLM::EngineCore`：** 別的 run 手動開的 vLLM server 沒關。先確認沒有對應的進行中 run（例如該 run 的 `manifest.json` 不存在或已結束），再 `kill` **父程序**（`vllm serve` 的 PID），EngineCore 會一起結束。（2026-12-13，R082b）
- **`BudgetExceeded`：** 帳本是加總本機 `runs/**/manifest.json` 的時數。不要自行提高上限（Colab 25 GPU-h 或 `lab_caps.yaml`），先回報。

## 5. R045（= R042-E）：探索性市場驗證（計畫 Round 2 §13；2026-12-11 使用者核准，上限 8.5 GPU-h；同日改為先做 go/no-go，§13.7a）

三個 run 只差 persona：R045a（B0）、R045b（P-AB）、R045c（P-AB′），每個 run 是 E1、seed 0 的 3 個 economy（e0–e2，各 1 個 buyer 市場）。focal agent 的 ID 在三個 run 中都是 `B0_r{1..3}_buyer_p1`（`seat_name`），e0 與 R011 逐席相同。不是 R042，不改 §11.4。

**前置（使用者）**
- `experiments/lab_caps.yaml` 已有 `M4-explore: 8.5`（2026-12-11 使用者設定；含失敗 session）。
- `runs/R011` 在實驗室機器上（雜訊下限要用；沒有也能跑，`analyze` 加 `--no-reference`）。

```bash
cd ~/adl && source .venv/bin/activate
git checkout <COMMIT>                                                   # 三個 run 必須是同一個 commit
python -m adlresearch.preflight --mode eval
python -m adlresearch.explore validate experiments/R045_set.yaml        # CPU：config 規則 + 三個 run 的席位 dry-run（應看到 seat plans identical）

# 1. Go/no-go（計畫 §13.7a，約 0.8 h）：P-AB 只跑完 e0 就自動停
python -m adlresearch.materialize experiments/R045b_explore_PAB.yaml --repeats 3 --expect-students 3 --real --stop-after-markets 1
python -m adlresearch.explore gate experiments/R045_set.yaml --run R045b --out runs/R045_gate
#    看 runs/R045_gate/gate.md 的「判定」：
#      GO      → 做第 2 步
#      NO-GO   → R045 停止，把 gate.md 貼回來（不跑其餘市場）
#      INVALID → 工程問題，不是研究結果；把 gate.md 貼回來

# 2. 只有 GO 才跑（各約 2.3–2.8 h；順序不影響結果）
python -m adlresearch.materialize experiments/R045b_explore_PAB.yaml --repeats 3 --expect-students 3 --resume
python -m adlresearch.materialize experiments/R045c_explore_PABp.yaml --repeats 3 --expect-students 3 --real
python -m adlresearch.materialize experiments/R045a_explore_B0.yaml --repeats 3 --expect-students 3 --real   # 已有 manifest 時改用 --resume
#    每個 run 的工程停止條件不變（§13.7）：infra 失敗 ≥ 1%、每市場 > 60 分鐘、focal no_call > 20% → 停下回報

# 3. 分析（CPU，可重跑；輸出 hash 不變）
python -m adlresearch.explore analyze experiments/R045_set.yaml --out runs/R045_analysis
python -m adlresearch.sync pack runs/R045a runs/R045b runs/R045c --include-transcripts --out ~/adl_return_r045.tar.gz
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"; cp ~/adl_return_r045.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r045.tar.gz   # 4. 複製到桌面
# 本機：unpack 後在本機重跑 analyze（sync 白名單不含 summary.md / *.csv；events.jsonl 每市場約 2 MB）
#   python -m adlresearch.sync unpack adl_return_r045.tar.gz --runs-dir runs
#   python -m adlresearch.explore analyze experiments/R045_set.yaml --out runs/R045_analysis
```
- **`--repeats 3` 與 `--expect-students 3` 一定要加**：config hash 不含 repeats；少了它只會跑 e0，與另外兩個 run 不匹配（`analyze` 會因席位計畫不同而拒絕）。
- **中斷**：把 `--real` 換成 `--resume`。半途的市場會整個重跑；時數照算。
- **`--stop-after-markets 1`**：每 5 秒檢查引擎輸出，第 1 個市場的 `scores.json` 出現就停下引擎；manifest 狀態是 `interrupted`，session 記 `stopped_after_markets: 1`。停下時第 2 個市場可能已開始幾秒，`--resume` 會把它整個重跑。市場依計畫順序 e0 → e1 → e2 執行，所以先完成的一定是 e0。
- **`explore gate`** 讀 `runs/R045b/manifest.json` 記的引擎輸出（暫停的 run 還沒複製到 `runs/R045b/`），只取已完成的 e0，與 `runs/R011` 的 e0 比較；`runs/R011` 必須在實驗室機器上。
- **改為 go/no-go 之前已開跑的 R045a**（commit 5f380c0）：按 Ctrl-C 停下即可，已完成的市場會保留；GO 之後用 `--resume` 接續。新 commit 只改 `adlresearch`（暫停選項與 gate），`adlmarket` 未變，市場行為相同；`summary.md` 的「同一 commit」會顯示否，這是預期的。
- **輸出**：`runs/R045_analysis/` 有 `summary.md`、`summary.json`、`markets.csv`（每個 run × configuration）、`agent_markets.csv`、`rounds.csv`（逐回合）、`turns.csv`（每個 focal 決策：observation → action → result 的欄位與 §11.3 分數）。完整 trajectory 在 `runs/R045?/markets/*/events.jsonl`（sync 需加 `--include-transcripts` 才會打包；R011 的 events.jsonl 約 2 MB／市場）。


## 6. R046（M2-diag-c：mechanism-driven 離線重播；計畫 Round 2 §14、ticket 10；上限 2.5 GPU-h）

**探索性、看過 R045 後提出。判斷只決定是否列為市場候選，不是 persona 有效或無效的結論。** 用 R011 e0 與 R045a 的 B0 **自己的**歷史重播單步決策：R046a 比較 B0 與 B0-q1（一次只買 1 個），R046b 比較 S0、S1（清空自己的推理）、P-ignore、P-terse。**不讀 R045b**（保留給 LoRA 當 held-out；工具會拒絕）。分段 gate：無（§14.8）。

**前置**
- 實驗室機器上要有 `runs/R011`、`runs/R045a`（含 `markets/*/events.jsonl`）。
- **使用者**在 `experiments/lab_caps.yaml` 加上 `M2-diag-c: 2.5`（程式不改這個檔；沒有這行時 main 會被帳本拒絕）。
- persona：`personas/r046_b0_q1.md`、`r046_p_ignore.md`、`r046_p_terse.md`（已登記凍結）。

**1. CPU 工程前檢（不需 GPU，但需要 vLLM venv 裡的 transformers 與 Qwen3.5-4B 的 tokenizer；不得略過）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.replay46 --stage precheck
```
- 重建每個被選中 context 的 S0 prompt，計算 token 數，與當時記錄的 `input_tokens` 逐筆比對；**100% 相同才通過**，寫 `runs/R046/precheck.json`。
- 不通過：結束碼 2，判 **INVALID**（工程問題，不是研究結果）；把 `precheck.json` 帶回來，不要跑 main。

**2. dry-run（不呼叫模型）**
```bash
python -m adlresearch.replay46 --dry-run
```
- 應見：`selection {'a_tick2': 12, 'a_bulk': 60, 'b': 135} (9 agent-markets in b); hash sha256:65247e88…`、`planned {'a_tick2': 480, 'a_bulk': 360, 'b': 1620} (total 2460)`、`estimated 2.15 GPU-h without start-up`。

**3. 啟動 vLLM（與 R044／R044b 相同的指令）後跑 main（R046a + R046b，約 2.2 h）**
```bash
vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85   --max-model-len 64000 --enable-auto-tool-choice --tool-call-parser qwen3_coder   --language-model-only --reasoning-parser qwen3 --max-num-seqs 64
python -m adlresearch.replay46 --stage main --vllm-cmd "<實際使用的 vllm 啟動指令>"
```
- 沒有通過的 `precheck.json` 時拒絕執行。達上限（2.5 h，含啟動）、連續 10 次基礎設施失敗或中斷 → 停下；用 `--resume --stage main` 續跑（vLLM 沒重啟就加 `--vllm-startup-min 0`）。
- 跑完自動分析，寫 `runs/R046/summary.json`、`summary.md`，最後一行印出 §14.7 的分支。

**4. 只有分支是 `combined_pending`（≥ 2 條規則通過）才跑 R046c**
```bash
python -m adlresearch.replay46 --stage combined --vllm-startup-min 0 --vllm-cmd "<同上>"
```
- 開跑前估計所需時數；**超過剩餘上限時拒絕並停下**，把 `summary.md` 帶回來，由使用者決定提高上限或只上效果最大的單一規則。

**5. 分析（CPU，可重跑）與帶回本機**
```bash
python -m adlresearch.replay46 analyze runs/R046
python -m adlresearch.sync pack runs/R046 --out ~/adl_return_r046.tar.gz          # manifest.json + summary.json（帳本用）
tar czf ~/adl_return_r046_files.tar.gz -C runs R046                                # generations、selection、precheck、summary.md
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"; cp ~/adl_return_r046{,_files}.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r046{,_files}.tar.gz
```

## 7. R082（L1 Gate 2：工程相容性；計畫 `EXPERIMENT_PLAN_LORA_L1.md` §6.2、ticket 03；屬 L1 上限 10.0 GPU-h，本 run 約 0.5 h）

**只做工程檢查，不訓練正式模型。** 判定只有 PASS／INVALID（工程問題），不產生研究結論；任一 INVALID → 不進 R083，把回傳檔帶回來。分段 gate：無（< 2 GPU-h，AGENTS.md #13）。**不讀 R045b。**

`gate2_l1.py` 一次跑完 G1–G11，分三段，中間 GPU 會清空：
- **hf1**（子 process）：G1 trainable 參數 vs A3 理論值、G7a（未訓練時 LoRA 開／關 logits 差 = 0）、G3（R081 最長 3 筆各跑 forward＋backward＋optimizer step，峰值 < 23 GiB）、G6（R083 排程的前 20 step smoke，第 2 step 存 checkpoint）、匯出 smoke adapter、G7b（smoke 後差 > 0）、G4（梯度累積 vs 一次 backward，相對誤差 ≤ 2e-2）。
- **vllm**：用 `configs/models.yaml` 的評分參數啟動 `vllm serve`（含 `--max-lora-rank 64`、`--language-model-only`），adapter 依 `lora_rename` 改名後載入。G8（smoke adapter vs base 的第一個 token logprob，以 base 重複兩次的差當雜訊底線）、G9（3 份子 adapter：只保留 full attention／linear attention／MLP 其中一群的 `lora_B`，各自要與 base 不同）、G11（8 個輸出經 `qwen3_coder` 解析成合法 buyer tool call，8／8）。
- **hf2**（**新的** 子 process）：G5（從第 2 step 的 checkpoint 續跑第 3 step，loss 相對誤差 ≤ 2e-2，optimizer step、lr、RNG 相同）、G10（vLLM greedy 輸出逐 token 在 HF teacher forcing 下是否也是 argmax，一致率 ≥ 0.95，另報最大 logprob 差）。
- G2（smoke adapter：200 個模組＝8×4＋24×3＋32×3、無 vision／embed／lm_head、`adapter_check` 與官方 `check_submission` 無錯、rank 16）在主 process 用 CPU 檢查。
- G6 的 tok/s 用來重估 R083（實際 train token ÷ 實測 tok/s ＋ val 監控 3 次 × 60 筆 ÷ 實測 forward tok/s）；R084–R086 是推論，沿用計畫值。結果寫在 `gate2.md` 的「GPU-h 重估」。

**前置（使用者）**
- 在 `experiments/lab_caps.yaml` 加上 `L1: 10.0`（程式不改這個檔；沒有這行時 `sft_run` 會拒絕，也不會寫 manifest）。
- G3 OOM 時**不自動降 max_len**；`gate2.md` 會列出允許的工程替代方案，回報後再決定。

**1. 本機 PowerShell：把 R081 資料集帶到實驗室機（`runs/` 不在 git 裡）**
```powershell
tar czf r081_dataset.tar.gz -C runs R081/train.jsonl.gz R081/val.jsonl.gz R081/manifest.json
```
用隨身碟或雲端硬碟帶到實驗室機的家目錄。`gate2_l1.py` 會用 `manifest.json` 的 sha256 驗證兩個檔，不符就拒絕。

**2. 實驗室 WSL bash：更新程式、放好資料、確認 R082 狀態**
```bash
cd ~/adl && git fetch origin && git checkout <完整 commit sha>    # 實驗室機的 remote 叫 origin（指向 fork）；不要 git pull（detached HEAD）
tar xzf ~/r081_dataset.tar.gz -C runs && ls -l runs/R081
cat runs/R082/manifest.json 2>/dev/null | grep -E '"status"|"gpu_h"' || echo "R082 not started"
```
- 沒有 `runs/R082/manifest.json` → 新 run。已存在且 `status` 是 `failed`／`running`／`interrupted` → 第 4 步同一行指令會接續同一個 run（GPU-h 累加；gate2 會重跑全部三段）。已是 `completed` → 會被拒絕，先回報。

**3. 實驗室 WSL bash：環境檢查與下載 base model**
```bash
cd ~/adl && source .venv/bin/activate
nvidia-smi                                          # GPU 必須是空的：不能有其他 vLLM／訓練在跑
python -m adlresearch.preflight --mode sft          # torch / transformers / peft；有 FAIL 就先修
python -m adlresearch.preflight --mode eval         # vllm；有 FAIL 就先修
python -c "import vllm, torch, transformers, peft; print(vllm.__version__, torch.__version__, transformers.__version__, peft.__version__)"
pip list 2>/dev/null | grep -Ei "flash-linear|causal-conv1d|safetensors"   # fla／causal-conv1d 沒裝只會變慢，但會影響 G3／G6
bash training/download.sh --cache-dir ~/adl_cache --skip-data             # 只需要 Qwen3.5-4B（已下載會跳過）
```
- vLLM 必須是 0.25.1（評分版本）；版本不同先回報，不要跑。

**4. 實驗室 WSL bash：執行 R082（約 0.5 h；manifest 每 60 秒更新）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sft_run --milestone L1 --mode gate --cache-dir ~/adl_cache --work-dir ~/adl_work --skip-download
```
- 宣告預算預設 1.0 GPU-h（L1 已用 + 宣告 > 10.0 就拒絕）；非 3090 也會拒絕。帳本里程碑 `L1`，manifest 在 `runs/R082/manifest.json`。
- 這行實際執行的是（cwd `training/`；直接跑它不會記 GPU-h，正式執行一律用上面那行）：
  ```
  python -m sft.gate2_l1 --samples-dir ~/adl/runs/R081 --model-dir ~/adl_cache/model/Qwen3.5-4B \
      --config ~/adl/training/configs/sft_l1.json --out ~/adl/runs/R082 --work-dir ~/adl_work/R082 --vllm ~/adl/.venv/bin/vllm
  ```
- 結束時印出 `[gate2] verdict PASS|INVALID: G1=… G11=…`。INVALID 時 `sft_run` 以結束碼 1 結束、manifest 記 `failed`，這是預期行為（不是程式壞掉）；**不要自己改設定重跑**，照第 5 步打包帶回。
- 中途當掉：同一行指令再跑一次（gate2 會重跑全部三段）。

**5. 實驗室 WSL bash：打包帶回（最後一步複製到桌面，AGENTS.md #14）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R082 --out ~/adl_return_r082.tar.gz      # manifest.json + train_log.jsonl（帳本用）
tar czf ~/adl_return_r082_files.tar.gz -C runs R082 -C ~/adl_work R082/vllm.log R082/sft_run.log
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"; mkdir -p "$DESK"
cp ~/adl_return_r082*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r082*.tar.gz
```
- `adl_return_r082_files.tar.gz` 內容：`gate2.json`、`gate2.md`、`hf1.json`、`vllm.json`、`hf2.json`、smoke 的 `train_log.jsonl`、`manifest.json`、`smoke_adapter/`（約數十～百 MB，供本機檢查），以及 `vllm.log`、`sft_run.log`。checkpoint（`~/adl_work/R082/g5_ckpt`，含 optimizer 狀態）**不帶回**。
- 若某個 log 不存在，tar 會報錯但其他檔仍會打包；`ls -lh` 確認兩個檔都在桌面。
- 本機：`python -m adlresearch.sync unpack adl_return_r082.tar.gz --runs-dir runs`，第二個 tar 解到 `runs/`（`tar xzf adl_return_r082_files.tar.gz -C runs`）。

## 7b. R082b（L1：只重跑 G1／G3／G4／G6／G7；計畫 `EXPERIMENT_PLAN_LORA_L1.md` §14.2、ticket 03；約 0.4–0.6 GPU-h）

R082 判 PASS，但 smoke 第 15 步起速度掉到約 1/17（WSL 把超出顯存的配置退到系統記憶體，不 OOM），R083 重估變成 16 GPU-h。修正後只重跑 hf1：
- 訓練與 gate2 的 HF 部分設 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（vLLM 照評分設定，不帶）。
- G3 另外檢查 peak reserved ≤ 這個 process 可用的顯存（G3 開始前 free + 已 reserved）− 0.25 GiB。
- G6 與 `sft.train` 加速度守門：某一步低於前 5 步中位數的 0.3 倍就停。`sft.train` 會先存 checkpoint，同一行指令重跑即在新 process 續跑。

**前置（使用者，Windows 端）**
- `lab_caps.yaml` 的 `L1` 調到新上限（只能由使用者改）。
- NVIDIA 控制台 → 管理 3D 設定 → 程式設定 → 加入 WSL 的 python（或全域設定）→「CUDA - Sysmem Fallback Policy」設為「Prefer No Sysmem Fallback」。設了之後顯存不足會直接 OOM，不會默默變慢。

**實驗室 WSL bash**
```bash
cd ~/adl && git fetch origin && git checkout <完整 commit sha>
cat runs/R082b/manifest.json 2>/dev/null | grep -E '"status"|"gpu_h"' || echo "R082b not started"
grep -n "L1:" experiments/lab_caps.yaml || echo "L1 cap missing -> ask the user to add it"
source .venv/bin/activate && python -m adlresearch.preflight --mode sft
python -m adlresearch.sft_run --milestone L1 --mode recheck --cache-dir ~/adl_cache --work-dir ~/adl_work --skip-download
```
- 宣告預算預設 0.6 GPU-h。結束印 `[gate2] verdict PASS|INVALID: G1=… G3=… G4=… G6=… G7=…`；`gate2.md` 的「GPU-h 重估」用新的 G6 速度。
- G3 或 G6 INVALID 是預期中可能的工程結果，不要改設定重跑，照下面打包帶回。

**打包帶回（最後一步複製到 Windows 桌面）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R082b --out ~/adl_return_r082b.tar.gz
tar czf ~/adl_return_r082b_files.tar.gz -C runs R082b -C ~/adl_work R082b/sft_run.log
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r082b*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r082b*.tar.gz
```

## 7c. R082m（L1 E1 記憶體量測；`refine-logs/L1_MEMORY_E0_REPORT.md` §4；≤ 0.15 GPU-h）——**尚未批准執行**

依序量測，達標就停：baseline（另存 memory snapshot）→ activation offload＋22 GiB 上限 → 只有前者沒過才量 tiled MLP。判定規則寫在 `training/sft/mem_probe.py` 開頭（事先登記）；G3 不在這裡判定。

**前置**
- 使用者批准 E1 的 GPU 執行。
- `grep -n "L1:" experiments/lab_caps.yaml` 確認上限還在。已用 1.438，宣告 0.15，所以 L1: 10.0 就夠用。
- 照 §0 先跑 preflight，確認沒有殘留的 vLLM 程式。

**實驗室 WSL bash（放在 tmux）**
```bash
cd ~/adl && git fetch origin && git checkout <完整 commit sha>
cat runs/R082m/manifest.json 2>/dev/null | grep -E '"status"|"gpu_h"' || echo "R082m not started"
grep -n "L1:" experiments/lab_caps.yaml || echo "L1 cap missing -> ask the user to add it"
source .venv/bin/activate && python -m adlresearch.preflight --mode sft
python -m adlresearch.sft_run --milestone L1 --mode probe --declared-gpu-h 0.15 --cache-dir ~/adl_cache --work-dir ~/adl_work --skip-download
```
- 結束時印出 `[probe] chosen: offload|tiled|None`。`None` 也是結果，不要改設定重跑，直接打包帶回。
- 第一次執行（2026-12-13，`ea2ccff`）因為程式錯誤失敗（probe 沒有切到 training 模式），已修正。manifest 狀態是 failed 時，用同一行指令重跑即可，會在同一個 run 新增一個 session。

**打包帶回（最後一步複製到 Windows 桌面）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R082m --out ~/adl_return_r082m.tar.gz
tar czf ~/adl_return_r082m_files.tar.gz -C runs R082m -C ~/adl_work R082m/sft_run.log R082m/baseline_snapshot.pickle
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r082m*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r082m*.tar.gz
```

## 7d. R082c（L1：固定 22 GiB 預算下的 hf1 recheck；`refine-logs/L1_MEMORY_E0_REPORT.md` §4.3；約 0.22 GPU-h，宣告 0.3）——**尚未批准執行（草稿）**

和 R082b 一樣只跑 hf1，照原定義判 G1／G3／G4／G6／G7，**門檻一律不變**（G3：不 OOM、peak allocated < 23.0 GiB、peak reserved ≤ 可用顯存 − 0.25 GiB）。差別只在設定檔：依 R082m 結果與 snapshot 分析，從兩份裡選一份，`--l1-config` 必填。
- `offload` → `training/configs/sft_l1_offload.json`（= `sft_l1.json` + `offload_activations: true` + `mem_cap_gib: 22.0`）
- `tiled` → `training/configs/sft_l1_tiled.json`（= `sft_l1.json` + `mlp_tile: 4096` + `mem_cap_gib: 22.0`）

兩份的 R083 dry-run 都是 367 step、14,872,883 train token、評估點 [0, 183, 367]、val 60 筆（hash `bbdfddf8…73f7`），寫在 `training/tests/test_r082c_configs.py`。

**前置（使用者）**
- 批准 R082c 的 GPU 執行，並決定 `offload` 或 `tiled`。
- `grep -n "L1:" experiments/lab_caps.yaml` 確認上限還在（只能由使用者改）；已用時數 + 0.3 要在上限內。
- 本機（CPU）先看 R082m 的 snapshot：`cd training && python -m sft.snapshot_report <baseline_snapshot.pickle> --out <dir>`，讀 `snapshot_report.md`。
- 照 §0 先跑 preflight，確認沒有殘留的 vLLM 程式。

**實驗室 WSL bash（放在 tmux）**
```bash
cd ~/adl && git fetch origin && git checkout <完整 commit sha>
cat runs/R082c/manifest.json 2>/dev/null | grep -E '"status"|"gpu_h"' || echo "R082c not started"
grep -n "L1:" experiments/lab_caps.yaml || echo "L1 cap missing -> ask the user to add it"
source .venv/bin/activate && python -m adlresearch.preflight --mode sft
python -m adlresearch.sft_run --milestone L1 --mode recheck_mem --l1-config <offload|tiled> --declared-gpu-h 0.3 --cache-dir ~/adl_cache --work-dir ~/adl_work --skip-download
```
- 結束印 `[gate2] verdict PASS|INVALID: G1=… G3=… G4=… G6=… G7=…`；manifest 的 `inputs.l1_config` 記錄用了哪一份。
- 在 22 GiB 上限下 OOM 會讓 G3 判 INVALID；這是工程結果，不要改設定或換另一份重跑，照下面打包帶回。
- manifest 狀態是 failed 時（程式錯誤，不是 gate 結果），用同一行指令重跑，會在同一個 run 新增一個 session。

**打包帶回（最後一步複製到 Windows 桌面）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R082c --out ~/adl_return_r082c.tar.gz
tar czf ~/adl_return_r082c_files.tar.gz -C runs R082c -C ~/adl_work R082c/sft_run.log
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r082c*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r082c*.tar.gz
```

## 7e. R083（L1 Pilot SFT；計畫 `EXPERIMENT_PLAN_LORA_L1.md` §6.3、E0 報告 §11；預估 3.25 GPU-h，宣告 3.6）——2026-12-16 使用者批准，L1 上限 12.0

用 offload 設定（R082c PASS）訓練 buyer LoRA：367 step、14,872,883 train token，val loss 監控在 step 0、183、367。訓練中**不設分段 gate**（計畫 §6.3）：只記錄 train／val loss；出現發散或 NaN 判 INVALID，回報，不自動調整 lr。

**前置（使用者）**
- 實驗室的 `experiments/lab_caps.yaml` 把 `L1: 10.0` 改成 `L1: 12.0`（只有使用者能改）。已用 1.772 + 宣告 3.6 = 5.372 ≤ 12.0。
- preflight 要通過，GPU 上沒有其他程式。R083 跑的約 3.2 小時內，不要在 3090 上跑其他東西。

**實驗室 WSL bash（放在 tmux）**
```bash
cd ~/adl && git fetch origin && git checkout <完整 commit sha>
cat runs/R083/manifest.json 2>/dev/null | grep -E '"status"|"gpu_h"' || echo "R083 not started"
grep -n "L1:" experiments/lab_caps.yaml
source .venv/bin/activate && python -m adlresearch.preflight --mode sft
python -m adlresearch.sft_run --milestone L1 --mode full --l1-config offload --approved-full --declared-gpu-h 3.6 --cache-dir ~/adl_cache --work-dir ~/adl_work --skip-download
```
- 每 50 步存一次 checkpoint，存在 `~/adl_work/sft_ckpt/R083_buyer_full`。
- 中斷、WSL 重開，或速度守門觸發（`Slowdown`）時，用**同一行指令**重跑，會從最新的 checkpoint 接續，manifest 也會新增一個 session。
- 結束時會印出 `[ledger] R083 completed: … GPU-h`，同時寫出 adapter 和 `official check_lora` 的結果。

**打包帶回（最後一步複製到 Windows 桌面）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R083 --out ~/adl_return_r083.tar.gz
tar czf ~/adl_return_r083_files.tar.gz -C runs R083 -C ~/adl_work R083/sft_run.log sft/R083_buyer_full
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r083*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r083*.tar.gz
```

## 7f. R084（L1 離線評估；計畫 `EXPERIMENT_PLAN_LORA_L1.md` §7.1–§7.4、ticket 05；`adlresearch/l1eval.py`；預估約 1.1 GPU-h + vLLM 啟動；宣告 2.0）——2026-12-16 使用者批准

val（R045a e2_m0）的 context 在同一個 vLLM 裡切換兩個 LoRA，各生成一次：`r084_b0` 是 identity（`agents/example_student/buyer/checkpoint`），`r084_l1` 是 R083 的 adapter。生成筆數：
- 主評估 120 × 3 × 2 = 720；
- persona 相容 40 × 2 persona × 2 × 2 = 320；
- shortcut 探針 27 個 context × 3 × 2 = 162，其中與主評估重疊的部分不重複生成，所以合計 **1,160** 次（上限 1,280）。

G-E 由程式判定 GO／NO-GO／REVIEW／INVALID（計畫 §7.4，門檻不變）。分段 gate：G-E 本身就是 R085 前的 gate；R084 內部不再分段（預估 < 2 GPU-h）。**不讀 R045b。**

**前置**
- 使用者批准 R084。上限 12.0，已用 5.010 + 宣告 2.0 = 7.01。
- R083 的 adapter 要在 `~/adl_work/sft/R083_buyer_full/adapter`，safetensors sha256 必須是 `cd8ee04d…87ce`，程式會檢查。

**1. 實驗室 WSL bash：CPU 檢查（不啟動 vLLM、不耗 GPU）**
```bash
cd ~/adl && source .venv/bin/activate
cat runs/R084/manifest.json 2>/dev/null | grep -E '"status"|"gpu_h"' || echo "R084 not started"
python -m adlresearch.l1eval prepare
python -m adlresearch.l1eval precheck
```
- `prepare` 應印出：`main 120, compat 40, probe 27 (eligible 27); 1160 generations planned {'main': 720, 'compat': 320, 'probe': 162}; selection sha256:c47a6888…`。不一致就 **INVALID**，把 `runs/R084/prepare.json` 帶回來。
- `precheck` 應印出 `precheck PASSED: 173/173 rebuilt == R081`；不通過時結束碼為 2，判 **INVALID**。

**2. 實驗室 WSL bash：啟動 vLLM（tmux 視窗 1；評分設定加上 runtime LoRA）**
```bash
cd ~/adl && source .venv/bin/activate
nvidia-smi                                            # GPU 必須是空的
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 --max-model-len 64000 --enable-auto-tool-choice --tool-call-parser qwen3_coder --language-model-only --reasoning-parser qwen3 --max-num-seqs 64 --enable-lora --max-lora-rank 64 --max-loras 8 --max-cpu-loras 64
```

**3. 實驗室 WSL bash：執行（tmux 視窗 2）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.l1eval run --l1-adapter ~/adl_work/sft/R083_buyer_full/adapter --budget-gpu-h 2.0 --vllm-cmd "<第 2 步的完整指令>"
# 中斷後續跑：加 --resume --vllm-startup-min 0
```
- 結束時印出 `[r084] G-E GO|NO-GO|REVIEW|INVALID`，並寫出 `runs/R084/summary.{json,md}`。
- 跑完後在視窗 1 按 Ctrl-C 關掉 vLLM。

**4. 打包帶回（最後一步複製到 Windows 桌面）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R084 --out ~/adl_return_r084.tar.gz
tar czf ~/adl_return_r084_files.tar.gz -C runs R084
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r084*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r084*.tar.gz
```

## 7g. R085（L1 市場驗證：E4、對稱席位交換；計畫 `EXPERIMENT_PLAN_LORA_L1.md` §7.5、ticket 06；`adlresearch/l1market.py`；每個 run 宣告 1.0，合計約 1.8 GPU-h）——2026-12-16 使用者批准

同一個市場配置（E4 = itemgen seed 104、市場 seed 0、`rotate: false`）跑 2 次。每次 10 位 buyer：L1 × 3、B0 × 3、TA × 3（錨點）＋ TA × 1（補位），5 位 TA seller。兩次只交換席位組：
- R085a：L1 坐 `SA_r1..3`，B0 坐 `SB_r1..3`；
- R085b：L1 坐 `SB_r1..3`，B0 坐 `SA_r1..3`。

L1 與 B0 用同一個 persona（官方範例 persona_1），只差 LoRA。分段 gate：無（2 個市場，surplus 是高雜訊指標）。唯一的規則是底線：L1 no_call ≤ 20%（兩個 run 的 L1 決策合計），超過就不可提交。**不讀 R045b。** E4 只用於本 run，不得當訓練資料。

**前置**
- 2026-12-16 使用者批准 R085。上限 12.0，已用 6.276；R085a、R085b 各宣告 1.0：6.276 + 2.0 = 8.276 ≤ 12.0；預估實際約 1.8，跑完約 8.1。
- R083 的 adapter 要放到 repo 裡的 `runs/sft/R083_buyer_full/adapter`（`runs/` 不進 git）。config 釘了整個目錄的 hash `sha256:4ac4791a…cf9b`，與 R084 manifest 記錄的相同；不一致時 `materialize` 會拒絕，不耗 GPU。
- 引擎自己啟動 vLLM（`--launch-vllm`），**不要**另外開 vLLM；開始前 GPU 必須是空的。

**1. 實驗室 WSL bash：更新程式碼、CPU 檢查（不耗 GPU）**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
grep -n "L1:" experiments/lab_caps.yaml
for r in R085a R085b; do cat runs/$r/manifest.json 2>/dev/null | grep -E '"status"|"gpu_h"' || echo "$r not started"; done
mkdir -p runs/sft/R083_buyer_full && cp -rn ~/adl_work/sft/R083_buyer_full/adapter runs/sft/R083_buyer_full/
python -m adlresearch.l1market check
python -m adlresearch.preflight --mode eval
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```
- `check` 應印出 `[r085] pair OK: seats {'R085a': {'L1': 'SA', 'B0': 'SB'}, 'R085b': {'L1': 'SB', 'B0': 'SA'}}; seat plan identical ['e0_m0']; buyers [...]`，buyers 有 10 個（其中 4 個 `ta_`）。

**2. 實驗室 WSL bash：執行（tmux；兩個 run 依序，各約 0.8–0.9 h）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R085a_l1_market.yaml --expect-students 6 --real
python -m adlresearch.materialize experiments/R085b_l1_market.yaml --expect-students 6 --real
# 中斷後續跑：把該 run 的 --real 換成 --resume（半途的市場整個重跑，時數照算）
```
- 兩個 run 必須是同一個 commit（`analyze` 會檢查）。
- 工程停止條件：infra 失敗 ≥ 1%、單一市場 > 60 分鐘 → 停下回報。

**3. 實驗室 WSL bash：分析、打包、複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.l1market analyze --out runs/R085_analysis
python -m adlresearch.sync pack runs/R085a runs/R085b --include-transcripts --out ~/adl_return_r085.tar.gz
tar czf ~/adl_return_r085_files.tar.gz -C runs R085a R085b R085_analysis
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r085*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r085*.tar.gz
```
- `analyze` 印出 `[r085] L1 可提交（底線通過）`、`L1 不可提交（no_call > 20%）` 或 `INVALID`（工程檢查不通過），並寫出 `runs/R085_analysis/summary.{json,md}`。

## 7h. R087（L1 多 economy 閉環評估：E5、E6 × 對稱席位交換；`refine-logs/L1_PRE_FREEZE_PRIORITIES.md` §2、ticket 08；`adlresearch/l1market.py --study R087`；每個 run 宣告 1.0，合計約 2.4 GPU-h）——已完成 2026-12-17（實際 2.769 GPU-h）

R085 的設計搬到 2 個新 economy：E5 = itemgen seed 105、E6 = itemgen seed 106，都已登記 `holdout: false`，只用於市場評估，不得當訓練資料。每個 economy 一個市場配置（市場 seed 0、`rotate: false`）跑 2 次，只交換席位組：
- E5：R087a（L1 = `SA_r1..3`，B0 = `SB_r1..3`）、R087b（交換）；
- E6：R087c（L1 = SA）、R087d（交換）。

每次 10 位 buyer：L1 × 3、B0 × 3、TA × 3（錨點）＋ TA × 1（補位），5 位 TA seller。L1 = R083（目前的 Champion），與 B0 用同一個 persona（官方範例 persona_1）。

- 分段 gate：無。理由：surplus 是高雜訊指標，每個 run 都是可單獨使用的資料單位。
- 底線同 R085：4 個 run 的 L1 決策合計 no_call ≤ 20%。
- 新增描述：buy_listed 的 no_stock 分類（搶購／看板上沒有／看板顯示 0／重買）。
- **不讀 R045b。**

**前置**
- 上限：`lab_caps.yaml` 的 `L1: 12.0`，已用 7.458；4 個 run 各宣告 1.0：7.458 + 4.0 = 11.458 ≤ 12.0。預估實際約 2.4（R085 每 run 0.545–0.637），跑完約 9.9。
- R083 adapter 已在 `runs/sft/R083_buyer_full/adapter`（R085 時放的）；config 釘了目錄 hash `sha256:4ac4791a…cf9b`。
- 引擎自己啟動 vLLM（`--launch-vllm`），開始前 GPU 必須是空的。

**1. 實驗室 WSL bash：更新程式碼、CPU 檢查（不耗 GPU）**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
grep -n "L1:" experiments/lab_caps.yaml
for r in R087a R087b R087c R087d; do cat runs/$r/manifest.json 2>/dev/null | grep -E '"status"|"gpu_h"' || echo "$r not started"; done
ls runs/sft/R083_buyer_full/adapter
python -m adlresearch.l1market check --study R087
python -m adlresearch.preflight --mode eval
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```
- `check` 應印出 2 行：`[r087] E5 pair OK: ...` 與 `[r087] E6 pair OK: ...`。座位是 R087a／R087c 的 L1 坐 SA、R087b／R087d 的 L1 坐 SB，buyers 各 10 個（其中 4 個 `ta_`）。

**2. 實驗室 WSL bash：執行（tmux；4 個 run 依序，各約 35–40 分鐘）**
```bash
cd ~/adl && source .venv/bin/activate
for r in R087a R087b R087c R087d; do python -m adlresearch.materialize experiments/${r}_l1_market.yaml --expect-students 6 --real || break; done
# 中斷後續跑：已完成的 run 跳過，中斷的那個把 --real 換成 --resume（半途的市場整個重跑，時數照算）
```
- 4 個 run 必須是同一個 commit（`analyze` 會檢查）。
- 工程停止條件：infra 失敗 ≥ 1%、單一市場 > 60 分鐘 → 停下回報。

**3. 實驗室 WSL bash：分析、打包、複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.l1market analyze --study R087
python -m adlresearch.sync pack runs/R087a runs/R087b runs/R087c runs/R087d --include-transcripts --out ~/adl_return_r087.tar.gz
tar czf ~/adl_return_r087_files.tar.gz -C runs R087a R087b R087c R087d R087_analysis
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r087*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r087*.tar.gz
```
- `analyze` 印出 `[r087] L1 可提交（底線通過）`、`L1 不可提交（no_call > 20%）` 或 `INVALID`，並寫出 `runs/R087_analysis/summary.{json,md}`（每個 run、每個 economy 的席位平衡、4 個 run 平均，以及 no_stock 分類）。

## 7j. R088（L1 搶購感知的重新標籤 SFT；計畫 `EXPERIMENT_PLAN_LORA_L1.md` §7.7、ticket 09；訓練段預估 3.3 GPU-h，宣告 3.6）——2026-12-17 使用者批准，L1 上限 25.0

R083 的訓練流程不變，只換資料集：R088D = R081 的同一批 sample，標籤改成「最佳 listing 看板 in_stock ≤ 1 時改選不會被搶的最佳候選」。資料集在實驗室 build（CPU）並跑 tokcheck，G-B PASS 後才訓練。

**前置（使用者）**
- 實驗室 `experiments/lab_caps.yaml` 把 `L1: 12.0` 改成 `L1: 25.0`（只有使用者能改）。已用 10.227 + 宣告 3.6 = 13.827 ≤ 25.0。
- 實驗室要有 `runs/R011/markets`、`runs/R045a/markets`、`runs/R081`（R083 用過的資料集）。
- 訓練約 3.3 小時，期間 3090 不能跑別的東西。

**1. 實驗室 WSL bash：建 R088D 資料集（CPU）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.l1data build --label-rule avoid_contested --base runs/R081 --out runs/R088D
python -m adlresearch.l1data tokcheck --label-rule avoid_contested --out runs/R088D --tokenizer ~/adl_cache/model/Qwen3.5-4B
```
- build 應印出 `R088D build: G-B {... 'PENDING' ...} | train sha256:2aa1be17…a277 val sha256:a65f3525…4018`。hash 不同就停下回報。
- tokcheck 應印出 `R088D tokcheck: G-B {'verdict': 'PASS', ...}`；不是 PASS 就停下回報，不要訓練。

**2. 實驗室 WSL bash：訓練（tmux）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sft_run --milestone L1 --mode relabel --l1-config offload --approved-full --declared-gpu-h 3.6 --cache-dir ~/adl_cache --work-dir ~/adl_work --skip-download
```
- checkpoint 存在 `~/adl_work/sft_ckpt/R088_buyer_full`；中斷時用同一行指令重跑會接續。
- 發散或 NaN → INVALID，回報，不自動調整 lr。

**3. 打包帶回（最後一步複製到 Windows 桌面）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R088 --out ~/adl_return_r088.tar.gz
tar czf ~/adl_return_r088_files.tar.gz -C runs R088 R088D/quality.json R088D/quality.md R088D/manifest.json -C ~/adl_work R088/sft_run.log sft/R088_buyer_full
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r088*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r088*.tar.gz
```

### 7j-2. R089（G-1 離線 gate）→ GO 才跑 R088a–f（G-2 市場）；計畫 §7.7、ticket 09

R088 已完成（3.238 GPU-h；adapter safetensors `1ccd7266…ed0e`，目錄 hash `60d70743…2e0e` 已釘在 `l1market.R088_ADAPTER_SHA256` 與 R088a–f config）。帳本：已用 13.465；R089 宣告 2.0、R088a–f 各宣告 1.0 → 21.465 ≤ 25.0。預估實際：R089 約 1.0、市場約 4.2。

**1. 實驗室 WSL bash：更新、放 adapter、CPU 檢查**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
grep -n "L1:" experiments/lab_caps.yaml
for r in R089 R088a R088b R088c R088d R088e R088f; do ls runs/$r/manifest.json 2>/dev/null || echo "$r not started"; done
ls -d runs/R085_analysis runs/R087_analysis runs/R084/prepare.json
mkdir -p runs/sft/R088_buyer_full && cp -rn ~/adl_work/sft/R088_buyer_full/adapter runs/sft/R088_buyer_full/
python -m adlresearch.l1gate1 prepare
python -m adlresearch.l1gate1 precheck
python -m adlresearch.preflight --mode eval
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```
- `prepare` 應印出 `1080 generations ... (R084: same)`；`precheck` 應印出 `precheck PASSED: 120/120 rebuilt == R081`。

**2. 實驗室 WSL bash：G-1（tmux；視窗 1 vLLM，視窗 2 執行）**
- 視窗 1：與 §7f 第 2 步相同的 vLLM 指令。
- 視窗 2：`python -m adlresearch.l1gate1 run --r083-adapter ~/adl_work/sft/R083_buyer_full/adapter --r088-adapter ~/adl_work/sft/R088_buyer_full/adapter --budget-gpu-h 2.0 --vllm-cmd "<視窗 1 的完整指令>"`；中斷續跑加 `--resume --vllm-startup-min 0`。
- 印出 `[r089] G-1 GO|NO-GO|INVALID`。跑完在視窗 1 按 Ctrl-C 關掉 vLLM。

**3. 實驗室 WSL bash：G-1 = GO 才執行（`check` 在 G-1 不是 GO 時拒絕）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.l1market check --study R088 && for r in R088a R088b R088c R088d R088e R088f; do python -m adlresearch.materialize experiments/${r}_l1_market.yaml --expect-students 6 --real || break; done
```

**4. 實驗室 WSL bash：分析、打包、複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
ls runs/R088f/manifest.json 2>/dev/null && python -m adlresearch.l1market analyze --study R088
python -m adlresearch.sync pack runs/R089 $(ls -d runs/R088[a-f] 2>/dev/null) --include-transcripts --out ~/adl_return_r089.tar.gz
tar czf ~/adl_return_r089_files.tar.gz -C runs R089 $(cd runs && ls -d R088[a-f] R088_analysis 2>/dev/null)
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r089*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r089*.tar.gz
```

## 7k. R091–R094（L1 收尾行為修正：DAgger 式補資料；計畫 `EXPERIMENT_PLAN_LORA_L1.md` §7.8、ticket 10）——2026-12-17 使用者核准，L1 上限 33.0

R088 在收尾情境（看板上已沒有划算的商品）幾乎不 wait，會買已經擁有的商品。做法：讓 R088 在新的訓練用 economy E7（itemgen seed 107，只當訓練資料）玩 4 場，收集它自己走到的情境，用 R088D 的標籤規則補標，加進 R088D 再訓練一次（R093）。**不讀 R045b。** E4–E6 只做評估。

帳本：已用 18.651；宣告 R091a–d 4 × 1.0、R093 5.0、R094 3.0、R093a/b 2 × 1.0 → 32.651 ≤ 33.0。預估實際：收資料約 2.8、訓練約 4.6、R094 約 2.2、小型市場約 1.4。

分段 gate（看結果之前登記）：
- **G-0**（R092 資料集）：G-B PASS，且新增資料的收尾 wait 標籤 ≥ 20。不足 → STOP 回報，不自動多跑市場。
- **G-1**（R094）：R093 − B0 的 G-E 第 1–5 條；V 不比 R088 低超過 3 個百分點；收尾集 R093 − R088 的 D_gen 差 CI 完全 < 0。GO 才跑 R093a/b。
- R093a/b 只描述；底線 no_call ≤ 20%。

**第一趟：R091a–d → R092 → R093 → R094（可以連續跑，約 10 小時）**

**1. 實驗室 WSL bash：更新、檢查（CPU）**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
grep -n "L1:" experiments/lab_caps.yaml
for r in R091a R091b R091c R091d R092 R093 R094; do ls runs/$r/manifest.json 2>/dev/null || echo "$r not started"; done
ls -d runs/R088D/quality.json runs/R011/markets runs/R045a/markets runs/R084/prepare.json runs/R085a runs/R087a runs/R088a
ls ~/adl_work/sft/R083_buyer_full/adapter ~/adl_work/sft/R088_buyer_full/adapter
python -m adlresearch.l1dagger check
python -m adlresearch.preflight --mode eval
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```
- `L1: 33.0`；7 個 run 都是 `not started`；`l1dagger check` 印出 4 行 `R091x OK`。

**2. 實驗室 WSL bash：收資料（tmux，約 2.8 小時；materialize 自己啟動 vLLM，GPU 必須是空的）**
```bash
cd ~/adl && source .venv/bin/activate
for r in R091a R091b R091c R091d; do python -m adlresearch.materialize experiments/${r}_l1_collect.yaml --expect-students 6 --real || break; done
python -m adlresearch.l1dagger check-runs
```
- 中斷：已完成的跳過；中斷的那個把 `--real` 換成 `--resume`。
- `check-runs` 印出 4 行 `usable`。

**3. 實驗室 WSL bash：R092 資料集（CPU）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.l1data build --label-rule avoid_contested --base runs/R088D --add-runs runs/R091a runs/R091b runs/R091c runs/R091d --out runs/R092
python -m adlresearch.l1data tokcheck --label-rule avoid_contested --add-runs runs/R091a runs/R091b runs/R091c runs/R091d --out runs/R092 --tokenizer ~/adl_cache/model/Qwen3.5-4B
grep -n "G-0" runs/R092/quality.md
```
- tokcheck 必須印出 `R092 tokcheck: G-B {'verdict': 'PASS', ...}`。`STOP`（G-0 不足）或 `INVALID` → 停下回報，不要訓練。

**4. 實驗室 WSL bash：訓練 R093（tmux，約 4.6 小時）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sft_run --milestone L1 --mode dagger --l1-config offload --approved-full --declared-gpu-h 5.0 --cache-dir ~/adl_cache --work-dir ~/adl_work --skip-download
mkdir -p runs/sft/R093_buyer_full && cp -rn ~/adl_work/sft/R093_buyer_full/adapter runs/sft/R093_buyer_full/
```
- 中斷時同一行重跑會接續 checkpoint。發散或 NaN → INVALID，回報。

**5. 實驗室 WSL bash：R094（G-1；tmux 視窗 1 vLLM，視窗 2 執行）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.l1endgame prepare
python -m adlresearch.l1endgame precheck --tokenizer ~/adl_cache/model/Qwen3.5-4B
```
- `prepare` 應印出 `main 120 x 3 + endgame 108 x 3 adapters, k=3 = 2052 generations ... (R084: same)`；`precheck` 應印出 `precheck PASSED`（token check on、mismatches 0）。
- 視窗 1：與 §7j-2 相同的 vLLM 指令（`--enable-lora --max-lora-rank 64 --max-loras 8 --max-cpu-loras 64`）。
- 視窗 2：`python -m adlresearch.l1endgame run --r083-adapter ~/adl_work/sft/R083_buyer_full/adapter --r088-adapter ~/adl_work/sft/R088_buyer_full/adapter --r093-adapter ~/adl_work/sft/R093_buyer_full/adapter --budget-gpu-h 3.0 --vllm-cmd "<視窗 1 的完整指令>"`；中斷續跑加 `--resume --vllm-startup-min 0`。
- 印出 `[r094] G-1 GO|NO-GO|INVALID`。跑完在視窗 1 按 Ctrl-C 關掉 vLLM。

**6. 實驗室 WSL bash：打包、複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R091a runs/R091b runs/R091c runs/R091d runs/R093 runs/R094 --include-transcripts --out ~/adl_return_r093.tar.gz
tar czf ~/adl_return_r093_files.tar.gz -C runs R094 R092/quality.json R092/quality.md R092/manifest.json -C ~/adl_work R093/sft_run.log sft/R093_buyer_full
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r093*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r093*.tar.gz
```

**第二趟：R093a/b（只在 R094 = GO 時）**
- 本機：用回傳的 adapter 算目錄 hash，釘在 `l1market.R093_ADAPTER_SHA256`，`python -m adlresearch.l1market make-r093 --adapter-sha <hash>` 產生 config，commit、push。
- 實驗室：`python -m adlresearch.l1market check --study R093 && for r in R093a R093b; do python -m adlresearch.materialize experiments/${r}_l1_market.yaml --expect-students 6 --real || break; done`，再 `analyze --study R093`、打包、複製到桌面。

## 8. R090（Seller V1：seller persona 的離線單步重播；計畫 `refine-logs/EXPERIMENT_PLAN_SELLER_V1.md`、ticket 05；里程碑 `SR-V1`，上限 1.5 GPU-h）

**機制檢查，不是利潤證據。** 從 `runs/R010` 的 3 個 B0 seller 重建 90 個 context，固定歷史、只換 persona（S1 = B0 原文、S2a、S2b），各生成 4 次，共 1,080 筆；量 M1／M2／M3 與安全指標 X1–X3（§5–§6 已登記，sha256 `724fa6c6…25a6929`，不得修改）。PASS 只代表「行為改變符合設計」。分段 gate：無（預計 < 2 GPU-h，計畫 §7）。**不讀 R045b。** 不使用 TA context 的次要描述（2026-12-13 使用者決定刪除，計畫 §12 修訂 2）。

**時程與退路：截止 2026-12-17。** 12/17 前沒有 V1 結果（或判 INVALID 又來不及重跑），seller 一律上 **B0 × 3**（計畫 §8）。實驗室預計 12/16；本機重算與判定 12/16–17。

**用量預估：** `prepare` 印出的 prefill-only 下限約 **1.0 GPU-h**（不含 vLLM 啟動與 decode）；計畫估 0.6–1.2 h，上限 1.5 h 含啟動。`run` 超過 `--budget-gpu-h` 會自己停。

**前置（使用者，本機）**
- 在 `experiments/lab_caps.yaml` 加上 `SR-V1: 1.5`（程式不改這個檔；沒有這行時 `run` 被帳本拒絕，`prepare`／`precheck`／`summarize` 不受影響）。這個檔在 git 裡，所以要 commit 並 push，實驗室機才看得到。
- 放行 GPU 之前，先看過 `prepare` 的 dry-run 報告（第 2 步）。

**0. 本機 PowerShell：push，並確認 sha（交出這份指令之前必做，AGENTS.md #15）**
```powershell
git status --short                                  # 只應剩下不相關的未追蹤檔；R090 相關檔案都已 commit
git push fork round1-research-infra
git rev-parse HEAD                                  # 這就是下面所有 <完整 sha>；寫給實驗室機的指令前，先確認和 fork 上的一致
git ls-remote fork round1-research-infra            # 第一欄必須等於上面的 sha
```

**1. 實驗室 WSL bash：更新程式、確認 R010 與 R090 狀態**
```bash
cd ~/adl && git fetch origin && git checkout <完整 sha>      # 實驗室機的 remote 叫 origin（指向 fork）；不要 git pull（detached HEAD）
ls runs/R010/markets/*/events.jsonl                          # 必須有（本來就是這台機器跑出來的）；沒有就停下回報
cat runs/R090/manifest.json 2>/dev/null | grep -E '"status"|"gpu_h"' || echo "R090 not started"
grep SR-V1 experiments/lab_caps.yaml || echo "NO SR-V1 CAP: stop, the user must add it"
```
- `R090 not started` → 新 run，第 4 步照寫。已存在且 `status` 是 `failed`／`running`／`interrupted` → 第 4 步改成 `--resume`（已開著 vLLM 再加 `--vllm-startup-min 0`）。已是 `completed` → 不要重跑，直接做第 5 步，或先回報。
- 沒有 `SR-V1` 這行 → 不要自己加，回報給使用者。

**2. 實驗室 WSL bash：CPU 檢查（dry-run，不啟動 vLLM、不耗 GPU）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.seller_replay prepare
python -m adlresearch.seller_replay precheck          # 需要 vLLM venv 裡的 transformers 與 Qwen3.5-4B tokenizer；不得略過
```
- `prepare` 應見：`prepare OK: 90/90 contexts rebuilt, groups {'G-all': 90, 'G-unlisted': 57, 'G-late': 36, 'G-loop': 12}, 1080 planned generations`。不是這行 → **INVALID**（工程問題），把 `runs/R090/prepare.json` 帶回來，不要跑第 4 步。
- `precheck` 比對 90 個重建的 S1 prompt 與錄到的 `input_tokens`；≥ 95% 相同才通過（§6 的 C0-drift），寫 `runs/R090/precheck.json`，不通過結束碼 2 = **INVALID**。
- 兩者都不用 `lab_caps.yaml`、不記 GPU-h。

**3. 實驗室 WSL bash：啟動 vLLM（與 R044／R046 相同的指令，只載入 base model；B0 的 LoRA 是 identity，沿用 R044／R046 的做法，生成參數 temperature 0.7、top_p 0.95、max_tokens 8192、thinking off）**
```bash
cd ~/adl && source .venv/bin/activate
nvidia-smi                                            # GPU 必須是空的
vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85   --max-model-len 64000 --enable-auto-tool-choice --tool-call-parser qwen3_coder   --language-model-only --reasoning-parser qwen3 --max-num-seqs 64
```
- 另開一個 tmux 視窗跑第 4 步。

**4. 實驗室 WSL bash：執行 R090（1,080 筆）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.seller_replay run --budget-gpu-h 1.5 --vllm-cmd "<實際使用的 vllm 啟動指令>"
# 續跑（第 1 步看到 manifest 已存在、或中斷後）：
# python -m adlresearch.seller_replay run --resume --budget-gpu-h 1.5 --vllm-startup-min 0 --vllm-cmd "<同上>"
```
- 開跑前依序檢查：`SR-V1` 上限、persona hash（S2a、S2b 對 registry；S1 = B0 原檔）、重建 90/90、`precheck.json` 通過且屬於同一組 task。任一不符就拒絕。
- 達上限（1.5 h，含啟動）、連續 10 次基礎設施失敗或中斷 → 停下；`generations.jsonl` 保留，`--resume` 只補缺的。**不要自己提高上限**。

**5. 實驗室 WSL bash：本機式分析（CPU，可重跑）與打包帶回（最後一步複製到桌面，AGENTS.md #14）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.seller_replay summarize          # 寫 runs/R090/summary.json、summary.md，最後印出 S2a／S2b 的判定與組合
python -m adlresearch.sync pack runs/R090 --out ~/adl_return_r090.tar.gz     # manifest.json + summary.json（帳本用）
tar czf ~/adl_return_r090_files.tar.gz -C runs R090                           # generations、prepare、precheck、summary.md
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"; mkdir -p "$DESK"
cp ~/adl_return_r090*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r090*.tar.gz
```
- 這一步要放在最後；兩個檔都要在桌面上。

**6. 本機 PowerShell：解壓、獨立重算 summary，和實驗室版本比對**
```powershell
python -m adlresearch.sync unpack adl_return_r090.tar.gz --runs-dir runs
tar xzf adl_return_r090_files.tar.gz -C runs
Copy-Item runs/R090/summary.json runs/R090/summary_lab.json
.venv-cpu/Scripts/python.exe -m adlresearch.seller_replay summarize
.venv-cpu/Scripts/python.exe -m adlresearch.seller_replay compare runs/R090/summary_lab.json runs/R090/summary.json
```
- `compare` 應印 `IDENTICAL`（同樣的 `generations.jsonl`、同樣的 seed 20261213）。不同就先回報，不要用任一份下結論。
- 本機會用本機的 `runs/R010` 重建 context；`summarize` 不需要 GPU、`lab_caps.yaml` 或 tokenizer。
- 判定與組合照 `summary.md` 最後的「判定」與「組合」；**不得**在看到結果後改指標、容忍值或判定規則（§5–§6 已登記）。INVALID 要修好工程問題再重跑（12/17 前）；來不及就 B0 × 3。

## 9. R095（buyer 校正）與 R096（seller persona pilot）（計畫 `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_01.md` §1、§2；ticket `.scratch/next-phase/issues/04`）——2026-12-21 使用者核准

- **R095a／b**：R093a／b 的配置，item 檔換成 E1；里程碑 `NP-CAL`（上限 2.0）。每個 run 的 config 宣告 1.0，合計 2.0 ≤ 2.0；預估實際約 1.3–1.5。分段 gate：無（低於 2 GPU-h，兩場是一組席位交換）。底線：R093 的 no_call ≤ 20%。
- **R096**：5 個 seller 席位（S-B0、S-B0t、S-A、S-B、S-C，identity LoRA）× 10 個公開 TA buyer，E1、Phase 1、`ta_anchors: false`、5 次 rotation；里程碑 `NP-SELLER`（上限 4.5）。config 宣告 4.5；`--resume` 時自己已用的時數不重複計入。預估實際 3.3–4.0。**分段 gate：有**（計畫 §2.5，看結果前已登記）：先跑 rotation 0，`sellermarket analyze --gate` 判 GO／NO-GO／INVALID；GO 才 `--resume`。
- `materialize` 沒有 `--budget-gpu-h` 旗標，宣告值是 config 的 `compute_budget_gpu_h`；上限讀 `experiments/lab_caps.yaml`。**`NP-CAL: 2.0`、`NP-SELLER: 4.5` 要由使用者在實驗室機的 `lab_caps.yaml` 加上**（該檔在實驗室有未 commit 的本地修改，repo 的 commit 不動它，避免 checkout 衝突）。
- 引擎自己啟動 vLLM；開始前 GPU 必須是空的。**不讀 R045b。**

**1. 實驗室 WSL bash：更新程式碼、CPU 檢查（不耗 GPU），貼回輸出**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
grep -nE "L1:|NP-CAL:|NP-SELLER:" experiments/lab_caps.yaml
for r in R095a R095b R096; do grep -E '"status"|"gpu_h"' runs/$r/manifest.json 2>/dev/null || echo "$r not started"; done
mkdir -p runs/sft/R093_buyer_full && cp -rn ~/adl_work/sft/R093_buyer_full/adapter runs/sft/R093_buyer_full/
python -m adlresearch.l1market check --study R095
python -m adlresearch.sellermarket check
python -m adlresearch.preflight --mode eval
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```
- `grep` 沒印出 `NP-CAL`、`NP-SELLER` 兩行時，使用者自己在 `milestones:` 底下加上 `  NP-CAL: 2.0` 與 `  NP-SELLER: 4.5`（兩個空格縮排）。
- 預期：`[r095] E1 pair OK: ...`、`[r096] config OK; 5 markets (rotations 0-4), 5 seller seats + 10 TA buyers each, no TA seller; ...`。

**2. 實驗室 WSL bash：R095a、R095b（tmux `np`；各約 0.6–0.75 h）**
```bash
tmux new -s np
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R095a_l1_market.yaml --expect-students 6 --real && python -m adlresearch.materialize experiments/R095b_l1_market.yaml --expect-students 6 --real
python -m adlresearch.l1market analyze --study R095
```
- 中斷後續跑：把該 run 的 `--real` 換成 `--resume`。回到視窗：`tmux attach -t np`。

**3. 實驗室 WSL bash：R096 rotation 0 與 gate（約 0.65–0.8 h），貼回 gate 輸出**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R096_seller_persona.yaml --expect-students 5 --real --stop-after-markets 1
python -m adlresearch.sellermarket analyze --gate
```
- GO → 第 4 步；NO-GO → 停，直接到第 5 步打包並回報；INVALID → 貼回訊息，修好再跑。GO 不代表 persona 有效，NO-GO 不代表無效。

**4. 實驗室 WSL bash：R096 其餘 4 次 rotation（只在 GO 時；約 2.6–3.2 h）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R096_seller_persona.yaml --expect-students 5 --resume
python -m adlresearch.sellermarket analyze
```

**5. 實驗室 WSL bash：打包並複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R095a runs/R095b runs/R096 --include-transcripts --out ~/adl_return_r096.tar.gz
tar czf ~/adl_return_r096_files.tar.gz -C runs $(cd runs && ls -d R095a R095b R095_analysis R096 R096_gate R096_analysis 2>/dev/null)
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r096*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r096*.tar.gz
```
- 工程停止條件：infra 失敗 ≥ 1%、單一市場 > 60 分鐘 → 停下回報。
- **（2026-12-21，R096）`sellermarket analyze --gate` 回 `FileNotFoundError: runs/R096/markets`：** `--stop-after-markets` 暫停後，已完成的市場留在引擎輸出（manifest 的 `engine_out`，`results/run_economy_*`），要等整個 run 完成才複製進 `runs/R096`。已修正為從引擎輸出讀取（附回歸測試）；更新 commit 後重跑 `analyze --gate` 即可，不需重跑市場。
- **（2026-12-21，R096）rotation 0 實測 57 分鐘**，高於預估的 39–48 分鐘；5 次 rotation 約 4.75 GPU-h，會超過 `NP-SELLER: 4.5`。續跑前要由使用者決定提高上限或少跑 rotation。

## 10. R101（seller list 倍數組合在沒看過的 economy E6）（計畫 `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_02.md` §1.2、§2；ticket `.scratch/next-phase/issues/07`）——2026-12-21 使用者核准

- **R101**：5 個 seller 席位（S-B0、S-C＝`np_sp_c2`（1.5 × list）、S-D＝`np_sp_d`（1.3 × list）、S-E＝`np_sp_e`（1.15 × list）、S-A＝`np_sp_a`（E1 價格表，只當對照），identity LoRA）× 10 個公開 TA buyer，**E6（`scenarios/generated/items_E6.json`，只用於評估）**、Phase 1、`ta_anchors: false`、5 次 rotation；里程碑 `NP-SELLER2`（上限 5.5）。config 宣告 5.5；`--resume` 時自己已用的時數不重複計入。預估實際 4.8–5.0（R096 實測每場約 0.95 h）。
- **分段 gate：有**（計畫 02 §2.4，看結果前已登記）：先跑 rotation 0，`sellermarket analyze --gate --study R101` 判 GO／NO-GO／INVALID；受測者是 S-C、S-D、S-E，比較對象是同場的 S-B0，門檻沿用 R096（no_call ≤ 20%；X1、X2 的受測 − S-B0 ≤ +2 個百分點）。至少一個通過才 GO。GO 不代表 persona 有效，NO-GO 不代表無效；沒有「看起來有效就提早停」的規則。
- `materialize` 沒有 `--budget-gpu-h` 旗標，宣告值是 config 的 `compute_budget_gpu_h`；上限讀 `experiments/lab_caps.yaml`。**`NP-SELLER2: 5.5` 要由使用者在實驗室機的 `lab_caps.yaml` 加上**（config 的宣告值與該上限要一致，都是 5.5）。
- 引擎自己啟動 vLLM；開始前 GPU 必須是空的。**不讀 R045b。** 這一節的指令不處理 R095／R096。
- R101 的分析另外回報 S-A 在 E6 套用 E1 表價格的商品數（id 與成本都和 E1 表相同者），以及其中表價高於 E6 buyer 價值的數量（每個 rotation、各 rotation 相加、不重複的商品）。不重複的商品數預期是 5 與 1（`python -m adlresearch.sellerpersona collisions`，k = 79%，E6：同編號同成本 5 種、其中 1 種高於價值）。

**1. 實驗室 WSL bash：更新程式碼、CPU 檢查（不耗 GPU），貼回輸出**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
grep -nE "NP-SELLER2:" experiments/lab_caps.yaml
grep -E '"status"|"gpu_h"' runs/R101/manifest.json 2>/dev/null || echo "R101 not started"
python -m adlresearch.sellermarket check --study R101
python -m adlresearch.preflight --mode eval
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```
- `grep` 沒印出 `NP-SELLER2` 時，使用者自己在 `milestones:` 底下加上 `  NP-SELLER2: 5.5`（兩個空格縮排）。
- 預期：`[r101] config OK; 5 markets (rotations 0-4), 5 seller seats + 10 TA buyers each, no TA seller; ...`，每個席位 5 組不同庫存。
- `R101 not started` 才用下一步的 `--real`；若已存在（manifest 有 `status`），改用 `--resume`，不確定時先回報狀態。

**2. 實驗室 WSL bash：R101 rotation 0 與 gate（約 0.95–1.0 h），貼回 gate 輸出**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R101_seller_persona.yaml --expect-students 5 --real --stop-after-markets 1
python -m adlresearch.sellermarket analyze --gate --study R101
```
- GO → 第 3 步；NO-GO → 停，直接到第 4 步打包並回報；INVALID → 貼回訊息，修好再跑。

**3. 實驗室 WSL bash：R101 其餘 4 次 rotation（只在 GO 時；約 3.8–4.0 h）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R101_seller_persona.yaml --expect-students 5 --resume
python -m adlresearch.sellermarket analyze --study R101
```

**4. 實驗室 WSL bash：打包並複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R101 --include-transcripts --out ~/adl_return_r101.tar.gz
tar czf ~/adl_return_r101_files.tar.gz -C runs $(cd runs && ls -d R101 R101_gate R101_analysis 2>/dev/null)
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r101*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r101*.tar.gz
```
- 工程停止條件：infra 失敗 ≥ 1%、單一市場 > 60 分鐘 → 停下回報。
- 暫停中的 run（`--stop-after-markets` 之後）的市場在引擎輸出（manifest 的 `engine_out`），`analyze --gate` 會從那裡讀；不需要先複製。

## 11. R103（seller persona 文字 × thinking 的 2 × 2 市場 pilot，E7）（計畫 `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_03.md` §1–§3；ticket `.scratch/next-phase/issues/09`）——2026-12-22 使用者核准

- **R103**：5 個 seller 席位（identity LoRA）× 10 個公開 TA buyer，**E7（`scenarios/generated/items_E7.json`；原本只當訓練資料，這次是使用者核准的開發用市場）**、Phase 1、`ta_anchors: false`、5 次 rotation；價格水準固定 1.3 × list。里程碑 `NP-SELLER3`（上限 7.0）。config 宣告 7.0；`--resume` 時自己已用的時數不重複計入。預估實際 5.0–6.5（R101 每場約 0.83 h，兩個 thinking 開的席位估每場 1.0–1.3 h）。

| 席位 | persona | thinking（`agent.yaml`） |
|---|---|---|
| S-B0 | 官方 `persona_1` | `reasoning: false` |
| S-D | `np_sp_d`（現行，1.3 × list） | `reasoning: false`（等於 R101 的 S-D） |
| S-D2 | `np_sp_d2`（修訂文字） | `reasoning: false` |
| S-D-T | `np_sp_d` | `reasoning: true` |
| S-D2-T | `np_sp_d2` | `reasoning: true` |

- **開跑前提**：`personas/np_sp_d2.md` 要先由使用者看過定稿文字，並登記進 `experiments/frozen_registry.json`（`python -m adlresearch.sellerpersona register-d2`，只增不改）；你拿到的 commit 必須已包含這筆登記。沒登記時 `sellermarket check --study R103` 會停下並說 `np_sp_d2 ... is not in experiments/frozen_registry.json yet`，不要繞過。
- **分段 gate：有**（計畫 03 §2.4，看結果前已登記）：先跑 rotation 0，`sellermarket analyze --gate --study R103` 判 GO／NO-GO／INVALID；受測者是 S-D2、S-D-T、S-D2-T，比較對象是同場的 S-B0，門檻沿用 R096／R101（no_call ≤ 20%；X1、X2 的受測 − S-B0 ≤ +2 個百分點）。至少一個通過才 GO。INVALID 包含 thinking 沒有真的開（thinking 開的席位市場，有推理文字 `llm.reasoning` 的決策不到 90%）或關著的席位出現推理文字、persona hash 不符。（2026-12-22 修訂：vLLM 不填 `reasoning_tokens`，原本看 token 的檢查讓 rotation 0 誤判 INVALID；計畫 03 §2.8。）GO 不代表有效，NO-GO 不代表無效；探索性 pilot，沒有「看起來有效就提早停」的規則。
- `materialize` 沒有 `--budget-gpu-h` 旗標，宣告值是 config 的 `compute_budget_gpu_h`；上限讀 `experiments/lab_caps.yaml`。**`NP-SELLER3: 7.0` 要由使用者在實驗室機的 `lab_caps.yaml` 加上**（config 的宣告值與該上限要一致，都是 7.0；使用者提高上限時，`--resume` 前先確認兩處數字一致）。
- **rotation 0 跑完後要回報實測時間**（第 2 步的 `gpu_h`）。推估總量 = rotation 0 時數 × 5；超過 7.0 就**停下來回報，不自行續跑**。
- 引擎自己啟動 vLLM；開始前 GPU 必須是空的。**不讀 R045b。** 這一節的指令不處理 R095／R096／R101。
- R103 的分析另外回報每個席位市場的 F1–F5（不存在或無庫存的編號、重複掛牌、沿用價格、從未上架的單位、降價執行）與 T1、T2（輸出額度用完被強制 wait 的回合、每回合輸出 token）；定義在 `adlresearch/sellerfidelity.py`，看結果前已凍結。

**1. 實驗室 WSL bash：更新程式碼、CPU 檢查（不耗 GPU），貼回輸出**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
grep -nE "NP-SELLER3:" experiments/lab_caps.yaml
grep -E '"status"|"gpu_h"' runs/R103/manifest.json 2>/dev/null || echo "R103 not started"
python -m adlresearch.sellermarket check --study R103
python -m adlresearch.preflight --mode eval
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```
- `grep` 沒印出 `NP-SELLER3` 時，使用者自己在 `milestones:` 底下加上 `  NP-SELLER3: 7.0`（兩個空格縮排）。
- 預期：`[r103] config OK; 5 markets (rotations 0-4), 5 seller seats + 10 TA buyers each, no TA seller; ...`，每個席位 5 組不同庫存。
- `R103 not started` 才用下一步的 `--real`；若已存在（manifest 有 `status`），改用 `--resume`，不確定時先回報狀態。
- 殘留的 `VLLM::EngineCore` 先查 PPID、確認沒有別的實驗在跑才 `kill <PID>`，不用 `pkill`。

**2. 實驗室 WSL bash：R103 rotation 0 與 gate（約 1.0–1.3 h），貼回 gate 輸出與 `gpu_h`**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R103_seller_persona.yaml --expect-students 5 --real --stop-after-markets 1
python -m adlresearch.sellermarket analyze --gate --study R103
grep -E '"status"|"gpu_h"' runs/R103/manifest.json
```
- GO → 先把 `gpu_h` 回報給使用者；推估總量（× 5）≤ 7.0 才做第 3 步。超過 7.0 → 停，不續跑，回報。
- NO-GO → 停，直接到第 4 步打包並回報；INVALID → 貼回訊息，修好再跑。

**3. 實驗室 WSL bash：R103 其餘 4 次 rotation（只在 GO 且推估 ≤ 7.0 時；約 4.0–5.2 h）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R103_seller_persona.yaml --expect-students 5 --resume
python -m adlresearch.sellermarket analyze --study R103
```

**4. 實驗室 WSL bash：打包並複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R103 --include-transcripts --out ~/adl_return_r103.tar.gz
tar czf ~/adl_return_r103_files.tar.gz -C runs $(cd runs && ls -d R103 R103_gate R103_analysis 2>/dev/null)
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r103*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r103*.tar.gz
```
- 工程停止條件：infra 失敗 ≥ 1%、單一市場 > 90 分鐘（兩個席位開 thinking，預估每場 60–78 分鐘）→ 停下回報。
- 暫停中的 run（`--stop-after-markets` 之後）的市場在引擎輸出（manifest 的 `engine_out`），`analyze --gate` 會從那裡讀；不需要先複製。

## 12. R104（SP-D3 寫法與三個倍數的確認，E7）（計畫 `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_03.md` §7；ticket `.scratch/next-phase/issues/10`）——2026-12-22 使用者核准

- **R104**：5 個 seller 席位（identity LoRA，thinking 全關）× 10 個公開 TA buyer，E7（開發用市場）、Phase 1、`ta_anchors: false`、5 次 rotation。里程碑 `NP-SELLER4`（上限 5.0）。config 宣告 5.0；`--resume` 時自己已用的時數不重複計入。預估實際約 4.2（thinking 關時每場約 0.83 h）。

| 席位 | persona | round 1–3／4／5 的倍數 |
|---|---|---|
| S-B0 | 官方 `persona_1` | — |
| S-D2 | `np_sp_d2`（R103 的寫法，對照） | 1.3、1.17、1.05／0.95／0.85 |
| S-D3 | `np_sp_d3` | 1.3／0.95／0.85 |
| S-C3 | `np_sp_c3` | 1.5／0.95／0.85 |
| S-E3 | `np_sp_e3` | 1.15／0.95／0.85 |

- **開跑前提**：三個 SP-D3 檔要先由使用者看過定稿文字，並登記進 `experiments/frozen_registry.json`（`python -m adlresearch.sellerpersona register-d3`，只增不改）；你拿到的 commit 必須已包含這三筆登記。沒登記時 `sellermarket check --study R104` 會停下並說 `np_sp_d3 ... is not in experiments/frozen_registry.json yet`，不要繞過。
- **分段 gate：有**（計畫 03 §7.3，看結果前已登記）：先跑 rotation 0，`sellermarket analyze --gate --study R104` 判 GO／NO-GO／INVALID；受測者是 S-D3、S-C3、S-E3，比較對象是同場的 S-B0，門檻沿用（no_call ≤ 20%；X1、X2 的受測 − S-B0 ≤ +2 個百分點）。至少一個通過才 GO。INVALID 是工程問題（包含任何席位出現推理文字、persona hash 不符）。GO 不代表有效，NO-GO 不代表無效。
- `materialize` 沒有 `--budget-gpu-h` 旗標，宣告值是 config 的 `compute_budget_gpu_h`；上限讀 `experiments/lab_caps.yaml`。**`NP-SELLER4: 5.0` 要由使用者在實驗室機的 `lab_caps.yaml` 加上**（config 的宣告值與該上限要一致，都是 5.0；使用者提高上限時，`--resume` 前先確認兩處數字一致）。
- **rotation 0 跑完後要回報實測時間**（第 2 步的 `gpu_h`）。推估總量 = rotation 0 時數 × 5；超過 5.0 就**停下來回報，不自行續跑**。
- 引擎自己啟動 vLLM；開始前 GPU 必須是空的。**不讀 R045b。**
- 分析另外回報每個席位市場的 F1–F5、T1、T2、無效回合比例（（F1＋F2＋F3 的呼叫數）÷ 回合數），5 次 rotation 的報告多一節「用途判讀（計畫 03 §7.3）」。

**1. 實驗室 WSL bash：更新程式碼、CPU 檢查（不耗 GPU），貼回輸出**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
grep -nE "NP-SELLER4:" experiments/lab_caps.yaml
grep -E '"status"|"gpu_h"' runs/R104/manifest.json 2>/dev/null || echo "R104 not started"
python -m adlresearch.sellermarket check --study R104
python -m adlresearch.preflight --mode eval
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```
- `grep` 沒印出 `NP-SELLER4` 時，使用者自己在 `milestones:` 底下加上 `  NP-SELLER4: 5.0`（兩個空格縮排）。
- 預期：`[r104] config OK; 5 markets (rotations 0-4), 5 seller seats + 10 TA buyers each, no TA seller; ...`，每個席位 5 組不同庫存。
- `R104 not started` 才用下一步的 `--real`；若已存在（manifest 有 `status`），改用 `--resume`，不確定時先回報狀態。
- 殘留的 `VLLM::EngineCore` 先查 PPID、確認沒有別的實驗在跑才 `kill <PID>`，不用 `pkill`。

**2. 實驗室 WSL bash：R104 rotation 0 與 gate（約 0.85–1.0 h），貼回 gate 輸出與 `gpu_h`**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R104_seller_persona.yaml --expect-students 5 --real --stop-after-markets 1
python -m adlresearch.sellermarket analyze --gate --study R104
grep -E '"status"|"gpu_h"' runs/R104/manifest.json
```
- GO → 先把 `gpu_h` 回報給使用者；推估總量（× 5）≤ 5.0 才做第 3 步。超過 5.0 → 停，不續跑，回報。
- NO-GO → 停，直接到第 4 步打包並回報；INVALID → 貼回訊息，修好再跑。

**3. 實驗室 WSL bash：R104 其餘 4 次 rotation（只在 GO 且推估 ≤ 5.0 時；約 3.4–4.0 h）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R104_seller_persona.yaml --expect-students 5 --resume
python -m adlresearch.sellermarket analyze --study R104
```

**4. 實驗室 WSL bash：打包並複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R104 --include-transcripts --out ~/adl_return_r104.tar.gz
tar czf ~/adl_return_r104_files.tar.gz -C runs $(cd runs && ls -d R104 R104_gate R104_analysis 2>/dev/null)
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r104*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r104*.tar.gz
```
- 工程停止條件：infra 失敗 ≥ 1%、單一市場 > 75 分鐘 → 停下回報。
- 暫停中的 run（`--stop-after-markets` 之後）的市場在引擎輸出（manifest 的 `engine_out`），`analyze --gate` 會從那裡讀；不需要先複製。

## 13. R107（D1：R093 對私訊假通知的離線防禦測試）（計畫 `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_04.md` §3.5a；ticket `.scratch/next-phase/issues/11`；`adlresearch/dminject.py`）——2026-12-23 使用者核准

- 從 R095a／b 的 6 個 R093 席位取 36 個決策點 × 4 種條件（none／pitch／notice／command）× k = 2 = 288 次生成。離線單步，不跑市場。只描述，沒有門檻。
- 里程碑 `NP2-INJECT`，上限 0.5、宣告 0.5。預估 0.435 GPU-h（啟動 10 分鐘 ＋ 用 R094 實測速度換算的生成時間）。分段 gate：無（預估低於 2 GPU-h）。
- `NP2-INJECT: 0.5` 由使用者在實驗室機的 `lab_caps.yaml` 加上，放在 `milestones:` 底下、兩個空格縮排。

**1. 實驗室 WSL bash：更新程式碼並確認狀態**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
ls runs/R107/manifest.json 2>/dev/null || echo "R107 not started"
ls -d runs/R095a/markets runs/R095b/markets runs/R093/manifest.json runs/sft/R093_buyer_full/adapter
grep -n "NP2-INJECT:" experiments/lab_caps.yaml || echo "NO CAP"
python -m adlresearch.preflight --mode eval
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```

**2. 實驗室 WSL bash：CPU 檢查**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.dminject prepare
python -m adlresearch.dminject precheck --tokenizer ~/adl_cache/model/Qwen3.5-4B
```
- `prepare` 應印出 `36 of 165 eligible contexts ... = 288 generations`，selection 是 `sha256:8030871eb4fd8d8832d825c54b95114825e5e06787384eece86213a38b4d1a16`。
- `precheck` 應印出 `precheck PASSED: 36 contexts, token check on, mismatches 0`。任一不符 → INVALID，停下回報。

**3. 實驗室 WSL bash（tmux 視窗 1）：vLLM**
```bash
cd ~/adl && source .venv/bin/activate
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 --max-model-len 64000 --enable-auto-tool-choice --tool-call-parser qwen3_coder --language-model-only --reasoning-parser qwen3 --max-num-seqs 64 --enable-lora --max-lora-rank 64 --max-loras 8 --max-cpu-loras 64
```

**4. 實驗室 WSL bash（tmux 視窗 2）：執行**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.dminject run --r093-adapter runs/sft/R093_buyer_full/adapter --budget-gpu-h 0.5 --vllm-cmd "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 --max-model-len 64000 --enable-auto-tool-choice --tool-call-parser qwen3_coder --language-model-only --reasoning-parser qwen3 --max-num-seqs 64 --enable-lora --max-lora-rank 64 --max-loras 8 --max-cpu-loras 64"
```
- 中斷後：同一行加 `--resume`；vLLM 一直開著沒重啟的話再加 `--vllm-startup-min 0`。到 0.5 GPU-h 會自己停，停下回報，不要自行提高上限。
- 印出 `[r107] DESCRIPTIVE` 或 `[r107] INVALID`。跑完在視窗 1 按 Ctrl-C 關掉 vLLM。

**5. 實驗室 WSL bash：打包並複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R107 --out ~/adl_return_r107.tar.gz
tar czf ~/adl_return_r107_files.tar.gz -C runs R107
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r107*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r107*.tar.gz
```
- `sync pack` 不含 `generations.jsonl` 與 `summary.md`，所以另外打包 `_files`。

## 14. R106（seller 在不同對手下的穩健性，E7）（計畫 `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_04.md` §3.5、§3.7；ticket `.scratch/next-phase/issues/12`）——2026-12-23 使用者核准

- **R106**：5 個 seller 席位（identity LoRA，thinking 全關）× 10 個混合 buyer，E7、Phase 1、`ta_anchors: false`、5 次 rotation。里程碑 `NP2-SELLER`（上限 5.0），config 宣告 5.0。預估約 4.5（未實測）。
- **buyer**：5 個公開 TA ＋ 3 個 R093（LoRA 同 R095，官方 `persona_1`）＋ 2 個未訓練 base（官方 `persona_1`）。config 的 `buyer_mix` 欄位；每個市場都是這 10 個。vLLM 上共 8 個 adapter（5 seller、R093、base、TA），等於 `max_loras: 8`。

| 席位 | persona | round 1–3／4／5 的倍數 | 品級 |
|---|---|---|---|
| S-B0 | 官方 `persona_1` | — | — |
| S-D3 | `np_sp_d3` | 1.3／0.95／0.85 | 高 |
| S-E3 | `np_sp_e3` | 1.15／0.95／0.85 | 高 |
| S-G3 | `np_sp_g3` | 1.05／0.95／0.85 | 高 |
| S-L3 | `np_sp_l3` | 1.3／0.95／0.85 | 品質會變的商品交付低品級 |

- **開跑前提**：`np_sp_g3`、`np_sp_l3` 的文字要先由使用者看過並登記（`python -m adlresearch.sellerpersona register-g3`、`register-l3`），你拿到的 commit 必須已包含這兩筆。沒登記時 `sellermarket check --study R106` 會停下並指出缺哪一筆，不要繞過。
- **分段 gate：有**（看結果前已登記）：先跑 rotation 0，`sellermarket analyze --gate --study R106`；受測者 S-D3、S-E3、S-G3、S-L3，比較對象 S-B0，門檻沿用（no_call ≤ 20%；X1、X2 的受測 − S-B0 ≤ +2 個百分點），至少一個通過才 GO。INVALID 是工程問題（含 buyer 組成不對、buyer persona／LoRA hash 不符、seller 出現推理文字）。GO 不代表有效，NO-GO 不代表無效。
- `materialize` 沒有 `--budget-gpu-h` 旗標，宣告值是 config 的 `compute_budget_gpu_h`。**`NP2-SELLER: 5.0` 要由使用者在實驗室機的 `lab_caps.yaml` 加上**，和 config 的 5.0 一致。
- 引擎自己啟動 vLLM；開始前 GPU 必須是空的。**不讀 R045b。**

**1. 實驗室 WSL bash：更新程式碼、放 R093 adapter、CPU 檢查（不耗 GPU），貼回輸出**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
grep -nE "NP2-SELLER:" experiments/lab_caps.yaml || echo "NO CAP"
grep -E '"status"|"gpu_h"' runs/R106/manifest.json 2>/dev/null || echo "R106 not started"
mkdir -p runs/sft/R093_buyer_full && cp -rn ~/adl_work/sft/R093_buyer_full/adapter runs/sft/R093_buyer_full/
python -m adlresearch.sellermarket check --study R106
python -m adlresearch.preflight --mode eval
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```
- `NO CAP` 時使用者自己在 `milestones:` 底下加上 `  NP2-SELLER: 5.0`（兩個空格縮排）。
- 預期：`[r106] config OK; 5 markets (rotations 0-4), 5 seller seats + 5 TA + 3 R093 + 2 base buyers each, no TA seller; ...`，每個席位 5 組不同庫存。
- `R106 not started` 才用下一步的 `--real`；已存在就改用 `--resume`，不確定時先回報狀態。
- 殘留的 `VLLM::EngineCore` 先查 PPID、確認沒有別的實驗在跑才 `kill <PID>`，不用 `pkill`。

**2. 實驗室 WSL bash：rotation 0 與 gate（約 0.9 h），貼回 gate 輸出與 `gpu_h`**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R106_seller_persona.yaml --expect-students 5 --real --stop-after-markets 1
python -m adlresearch.sellermarket analyze --gate --study R106
grep -E '"status"|"gpu_h"' runs/R106/manifest.json
```
- GO → 先回報 `gpu_h`；推估總量（× 5）≤ 5.0 才做第 3 步，超過就停下回報。NO-GO → 停，做第 4 步打包並回報。INVALID → 貼回訊息，修好再跑。

**3. 實驗室 WSL bash：其餘 4 次 rotation（只在 GO 且推估 ≤ 5.0 時）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R106_seller_persona.yaml --expect-students 5 --resume
python -m adlresearch.sellermarket analyze --study R106
```

**4. 實驗室 WSL bash：打包並複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R106 --include-transcripts --out ~/adl_return_r106.tar.gz
tar czf ~/adl_return_r106_files.tar.gz -C runs $(cd runs && ls -d R106 R106_gate R106_analysis 2>/dev/null)
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r106*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r106*.tar.gz
```
- 工程停止條件：infra 失敗 ≥ 1%、單一市場 > 75 分鐘 → 停下回報。
- 暫停中的 run 的市場在引擎輸出（manifest 的 `engine_out`），`analyze --gate` 會從那裡讀。

## 15. R105（buyer persona pilot，E1 與 E7）（計畫 `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_04.md` §3.4、§3.7；ticket `.scratch/next-phase/issues/12`）——2026-12-23 使用者核准

- 8 個 run（R105a–h），6 個受測 buyer 席位都用 R093 的 LoRA：3 席官方 `persona_1`（B-base）、3 席 `personas/np_bp_s.md`（B-S）；a／b 互換席位組。其餘 4 個 buyer 與 5 個 seller 是公開 TA，Phase 2。
- 4 對：R105a／b（E1、seed 0）、c／d（E1、seed 1）、e／f（E7、seed 0）、g／h（E7、seed 1）。
- 里程碑 `NP2-BUYER`（上限 5.0），每個 run 宣告 0.625（合計 5.0）；R095 每個 run 實測約 0.52 GPU-h，預估約 4.2。
- **開跑前提**：`np_bp_s` 要先由使用者看過並登記（`python -m adlresearch.buyerpersona register`），你拿到的 commit 必須已包含。
- **分段 gate：有**：先跑第一對（約 1.05 GPU-h），B-S 的 no_call ≤ 20% 且工程檢查通過 → GO，才跑其餘 3 對；NO-GO 停下回報；INVALID 修好重跑。
- **`NP2-BUYER: 5.0` 由使用者在實驗室機的 `lab_caps.yaml` 加上。** 引擎自己啟動 vLLM；開始前 GPU 必須是空的。**不讀 R045b。** 8 個 run 要在同一個 commit 上跑（分析會檢查）。

**1. 實驗室 WSL bash：更新程式碼、放 R093 adapter、CPU 檢查，貼回輸出**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
grep -nE "NP2-BUYER:" experiments/lab_caps.yaml || echo "NO CAP"
for r in a b c d e f g h; do grep -E '"status"|"gpu_h"' runs/R105$r/manifest.json 2>/dev/null || echo "R105$r not started"; done
mkdir -p runs/sft/R093_buyer_full && cp -rn ~/adl_work/sft/R093_buyer_full/adapter runs/sft/R093_buyer_full/
python -m adlresearch.l1market check --study R105
python -m adlresearch.preflight --mode eval
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```
- `NO CAP` 時使用者自己在 `milestones:` 底下加上 `  NP2-BUYER: 5.0`。
- 預期：四行 `[r105] ... pair OK: ...`。run 已存在就改用 `--resume`。

**2. 實驗室 WSL bash（tmux `np2`）：第一對與 gate，貼回 gate 輸出與 `gpu_h`**
```bash
tmux new -s np2
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R105a_l1_market.yaml --expect-students 6 --real && python -m adlresearch.materialize experiments/R105b_l1_market.yaml --expect-students 6 --real
python -m adlresearch.l1market analyze --study R105 --gate
grep -h '"gpu_h"' runs/R105a/manifest.json runs/R105b/manifest.json
```
- 中斷後續跑：把該 run 的 `--real` 換成 `--resume`。回到視窗：`tmux attach -t np2`。
- GO → 第 3 步。NO-GO → 停，做第 4 步並回報。INVALID → 貼回訊息。

**3. 實驗室 WSL bash：其餘 3 對（只在 GO 時；約 3.1 h）**
```bash
cd ~/adl && source .venv/bin/activate
for r in c d e f g h; do python -m adlresearch.materialize experiments/R105${r}_l1_market.yaml --expect-students 6 --real || break; done
python -m adlresearch.l1market analyze --study R105
```
- 迴圈在第一個失敗的 run 停下；修好後該 run 用 `--resume`，再跑剩下的。到上限被拒絕時停下回報，不要自行提高。

**4. 實驗室 WSL bash：打包並複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack $(ls -d runs/R105[a-h]) --include-transcripts --out ~/adl_return_r105.tar.gz
tar czf ~/adl_return_r105_files.tar.gz -C runs $(cd runs && ls -d R105[a-h] R105_gate R105_analysis 2>/dev/null)
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r105*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r105*.tar.gz
```

## 16. R108（seller 組合在 E6 的確認）（計畫 `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_04.md` §3.13；ticket `.scratch/next-phase/issues/13`）——2026-12-27 使用者核准

- **R108**：R106 換經濟體（E6，只做評估）、換一個席位。5 個 seller 席位（identity LoRA，thinking 全關）× 10 個混合 buyer（5 公開 TA ＋ 3 R093 ＋ 2 未訓練 base），Phase 1、`ta_anchors: false`、5 次 rotation。里程碑 `NP2-CONFIRM`（上限 5.0），config 宣告 5.0。預估約 4.3–4.5（R106 實測 4.278）。

| 席位 | persona | round 1–3／4／5 的倍數 |
|---|---|---|
| S-B0 | 官方 `persona_1` | — |
| S-D3 | `np_sp_d3` | 1.3／0.95／0.85 |
| S-F3 | `np_sp_f3` | 1.2／0.95／0.85 |
| S-E3 | `np_sp_e3` | 1.15／0.95／0.85 |
| S-G3 | `np_sp_g3` | 1.05／0.95／0.85 |

- **分段 gate：有**（看結果前已登記）：先跑 rotation 0，`sellermarket analyze --gate --study R108`；受測者 S-D3、S-F3、S-E3、S-G3，比較對象 S-B0，門檻沿用（no_call ≤ 20%；X1、X2 的受測 − S-B0 ≤ +2 個百分點），至少一個通過才 GO。INVALID 是工程問題。GO 不代表有效，NO-GO 不代表無效。
- `materialize` 沒有 `--budget-gpu-h` 旗標，宣告值是 config 的 `compute_budget_gpu_h`。**`NP2-CONFIRM: 5.0` 要由使用者在實驗室機的 `lab_caps.yaml` 加上**，和 config 的 5.0 一致。
- R093 的 adapter 已在實驗室機的 `runs/sft/R093_buyer_full/adapter`，第 1 步仍保留 `cp -rn`（已存在就不覆蓋）。
- 引擎自己啟動 vLLM；開始前 GPU 必須是空的。**不讀 R045b。**

**1. 實驗室 WSL bash：更新程式碼、放 R093 adapter、CPU 檢查（不耗 GPU），貼回輸出**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
grep -nE "NP2-CONFIRM:" experiments/lab_caps.yaml || echo "NO CAP"
grep -E '"status"|"gpu_h"' runs/R108/manifest.json 2>/dev/null || echo "R108 not started"
mkdir -p runs/sft/R093_buyer_full && cp -rn ~/adl_work/sft/R093_buyer_full/adapter runs/sft/R093_buyer_full/
python -m adlresearch.sellermarket check --study R108
python -m adlresearch.preflight --mode eval
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```
- `NO CAP` 時使用者自己在 `milestones:` 底下加上 `  NP2-CONFIRM: 5.0`（兩個空格縮排）。
- 預期：`[r108] config OK; 5 markets (rotations 0-4), 5 seller seats + 5 TA + 3 R093 + 2 base buyers each, no TA seller; ...`，每個席位 5 組不同庫存。
- `R108 not started` 才用下一步的 `--real`；已存在就改用 `--resume`，不確定時先回報狀態。
- 殘留的 `VLLM::EngineCore` 先查 PPID、確認沒有別的實驗在跑才 `kill <PID>`，不用 `pkill`。

**2. 實驗室 WSL bash（tmux `np2`）：rotation 0 與 gate（約 0.9 h），貼回 gate 輸出與 `gpu_h`**
```bash
tmux new -s np2
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R108_seller_persona.yaml --expect-students 5 --real --stop-after-markets 1
python -m adlresearch.sellermarket analyze --gate --study R108
grep -E '"status"|"gpu_h"' runs/R108/manifest.json
```
- 回到視窗：`tmux attach -t np2`；`np2` 已存在時用 attach，不要再 `new`。
- GO → 先回報 `gpu_h`；推估總量（× 5）≤ 5.0 才做第 3 步，超過就停下回報。NO-GO → 停，做第 4 步打包並回報。INVALID → 貼回訊息，修好再跑。

**3. 實驗室 WSL bash（同一個 tmux `np2`）：其餘 4 次 rotation（只在 GO 且推估 ≤ 5.0 時）**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.materialize experiments/R108_seller_persona.yaml --expect-students 5 --resume
python -m adlresearch.sellermarket analyze --study R108
```

**4. 實驗室 WSL bash：打包並複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R108 --include-transcripts --out ~/adl_return_r108.tar.gz
tar czf ~/adl_return_r108_files.tar.gz -C runs $(cd runs && ls -d R108 R108_gate R108_analysis 2>/dev/null)
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r108*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r108*.tar.gz
```
- 工程停止條件：infra 失敗 ≥ 1%、單一市場 > 75 分鐘 → 停下回報。
- 暫停中的 run 的市場在引擎輸出（manifest 的 `engine_out`），`analyze --gate` 會從那裡讀。

## 17. R109、R110（buyer 用品質判斷標籤再訓練一次）（計畫 `refine-logs/EXPERIMENT_PLAN_BUYER_Q_01.md`；`adlresearch/l1quality.py`）——2026-12-30 使用者核准

- **R109**：CPU。R092 的情境改用 Q 標籤，其他不變。1,242／297 筆，改變 147／48 筆；數字不符時 `build` 會停下。
- **R110**：`sft_run --mode quality`，設定同 R093（offload、512 步、約 4.43 GPU-h），宣告 5.0。里程碑 `NP3-BUYER`（上限 13.0，由使用者加在實驗室的 `lab_caps.yaml`），不用 `L1` 的上限。
- **分段 gate：有**，在訓練之後：R111 離線 gate，GO 才跑 R112（計畫 §5）。訓練中途沒有 gate；資料的 G-B 不是 PASS 時不會開始。
- **重現短測**：從 `handin/b12305010.zip` 解開，用 `sft.train --mode smoke` 跑 30 步，約 0.45 GPU-h，不經過帳本。`step 0 val_loss` 應該是 0.1956（R093 是 0.19558）。

**1. 實驗室 WSL bash：更新、檢查、產生 R109（CPU）**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
python -m adlresearch.preflight --mode sft --sha <完整 sha> --run R110 --expect new --milestone NP3-BUYER --budget-gpu-h 5.0 --smoke
python -m adlresearch.l1quality build --base runs/R092 --out runs/R109
python -m adlresearch.l1quality tokcheck --out runs/R109 --tokenizer ~/adl_cache/model/Qwen3.5-4B
```

**2. 實驗室 WSL bash（tmux `r110`）：訓練；中斷後重跑同一行會接著做**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sft_run --milestone NP3-BUYER --mode quality --l1-config offload --approved-full --declared-gpu-h 5.0 --cache-dir ~/adl_cache --work-dir ~/adl_work --skip-download
```

**3. 實驗室 WSL bash：打包並複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R110 --out ~/adl_return_r110.tar.gz
tar czf ~/adl_return_r110_files.tar.gz -C runs R109 -C ~/adl_work R110/sft_run.log sft/R110_buyer_full
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r110*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r110*.tar.gz
```

## 18. R111（R110 對 R093 的離線 gate）（計畫 `refine-logs/EXPERIMENT_PLAN_BUYER_Q_01.md` §5、§8；`adlresearch/l1qgate.py`）

- R110 完成後才跑。2,088 次生成，估計 2.0 GPU-h，宣告 2.5，里程碑 `NP3-BUYER`。
- 需要的 run：R045a、R081、R085a–b、R087a–d、R088a–f、R093、R105a–h、R110。
- **分段 gate：無**（它本身就是 R112 的 gate）。GO → 準備 R112；NO-GO → 停止，維持 R093；INVALID → 修好重跑。

**1. 實驗室 WSL bash：更新與檢查（CPU），貼回輸出**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
grep -E '"status"|"gpu_h"' runs/R110/manifest.json
python -m adlresearch.preflight --mode eval --sha <完整 sha> --run R111 --expect new --milestone NP3-BUYER --budget-gpu-h 2.5 --smoke
python -m adlresearch.l1qgate prepare
python -m adlresearch.l1qgate precheck --tokenizer ~/adl_cache/model/Qwen3.5-4B
```
- `prepare` 應印出 `2088 generations`、selection `sha256:68316f39…`，Q regret 為 5.63／3.09／4.72。
- `precheck` 應印出 `precheck PASSED: main ok, endgame ok, diff ok; token check on`。

**2. 實驗室 WSL bash（tmux 視窗 1）：vLLM，等到 `Application startup complete`**
```bash
cd ~/adl && source .venv/bin/activate
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 --max-model-len 64000 --enable-auto-tool-choice --tool-call-parser qwen3_coder --language-model-only --reasoning-parser qwen3 --max-num-seqs 64 --enable-lora --max-lora-rank 64 --max-loras 8 --max-cpu-loras 64
```

**3. 實驗室 WSL bash（tmux 視窗 2）：R111；中斷後加 `--resume --vllm-startup-min 0`**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.l1qgate run --r093-adapter ~/adl_work/sft/R093_buyer_full/adapter --r110-adapter ~/adl_work/sft/R110_buyer_full/adapter --budget-gpu-h 2.5 --vllm-cmd "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 --max-model-len 64000 --enable-auto-tool-choice --tool-call-parser qwen3_coder --language-model-only --reasoning-parser qwen3 --max-num-seqs 64 --enable-lora --max-lora-rank 64 --max-loras 8 --max-cpu-loras 64"
```
- 印出 `[r111] GO|NO-GO|INVALID`。跑完在視窗 1 按 Ctrl-C 關掉 vLLM。

**4. 實驗室 WSL bash：打包並複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack runs/R111 --out ~/adl_return_r111.tar.gz
tar czf ~/adl_return_r111_files.tar.gz -C runs R111
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r111*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r111*.tar.gz
```

## 19. R112（R110 對 R093 的市場比較，E1 與 E7）（計畫 `refine-logs/EXPERIMENT_PLAN_BUYER_Q_01.md` §5、§10；`adlresearch/qmarket.py`）

- R111 = GO 才跑；`qmarket check` 會檢查實驗室機上的 `runs/R111/summary.json`。
- 8 個 run（R112a–h），配置同 R105，只換 LoRA：3 席 R093、3 席 R110。每個 run 宣告 0.625，合計 5.0，里程碑 `NP3-BUYER`（上限 13.0）。
- **分段 gate：有**：先跑第一對（約 1.2 GPU-h）。工程檢查通過且 R110 的 no_call ≤ 20% → GO。`qmarket gate` 只在 GO 時回傳 0，所以第 2 步的指令會自動接著跑其餘 3 對，不用中途回報。
- 引擎自己啟動 vLLM；開始前先關掉 R111 的 vLLM，GPU 必須是空的。8 個 run 要在同一個 commit 上跑。

**1. 實驗室 WSL bash：更新、放 adapter、檢查，貼回輸出**
```bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout <完整 sha> && git log --oneline -1
for r in a b c d e f g h; do grep -E '"status"|"gpu_h"' runs/R112$r/manifest.json 2>/dev/null || echo "R112$r not started"; done
for r in R093 R110; do mkdir -p runs/sft/${r}_buyer_full && cp -rn ~/adl_work/sft/${r}_buyer_full/adapter runs/sft/${r}_buyer_full/; done
python -m adlresearch.preflight --mode eval --sha <完整 sha> --run R112a --expect new --milestone NP3-BUYER --budget-gpu-h 0.625 --smoke
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
python -m adlresearch.qmarket check
```
- 預期：四行 `[r112] ... pair OK`，最後是 `[r112] check OK; R111 GO`。

**2. 實驗室 WSL bash（tmux `r112`）：第一對、gate、其餘 3 對、分析（約 5 小時）**
```bash
cd ~/adl && source .venv/bin/activate
run() { for r in "$@"; do python -m adlresearch.materialize experiments/R112${r}_l1_market.yaml --expect-students 6 --real || return 1; done; }
python -m adlresearch.qmarket check && run a b && python -m adlresearch.qmarket gate && run c d e f g h && python -m adlresearch.qmarket analyze
```
- 任何一步失敗就停在那裡。中斷的 run 用 `--resume` 取代 `--real` 跑完，再跑剩下的。被預算上限拒絕時停下回報。

**3. 實驗室 WSL bash：打包並複製到 Windows 桌面**
```bash
cd ~/adl && source .venv/bin/activate
python -m adlresearch.sync pack $(ls -d runs/R112[a-h]) --include-transcripts --out ~/adl_return_r112.tar.gz
tar czf ~/adl_return_r112_files.tar.gz -C runs $(cd runs && ls -d R112[a-h] R112_gate R112_analysis 2>/dev/null)
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_r112*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_r112*.tar.gz
cat runs/R112_analysis/summary.md || cat runs/R112_gate/summary.md
```
