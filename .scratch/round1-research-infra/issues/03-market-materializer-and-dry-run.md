# 03: Market Materializer 與 Dry-run 座位檢查

**Status:** resolved
**Blocked by:** 01
**平行：** Wave B，可與 02、07、10 同時進行
**Spec：** Marketplace Evaluation Pipeline（stories 42–45、49–50）、Implementation Decisions「Market materializer」

## Objective
從一份 experiment config 自動產生評估所需的 agents 目錄與本地 economy config 副本，並在零 GPU 下驗證座位分配；同時產出一份 mock run 目錄，作為 04／05 的測試 fixture。

## Scope
**包含**
- 依 variants 產生每個 replica 一個 agent 資料夾（命名可回推 variant 與 replica）：LoRA 以引用或連結方式放入 `checkpoint/`、persona 1·1·1、`agent.yaml` 固定 `reasoning: false`。
- 產生本地 economy config 副本：`market_count: max`、`save_trajectories: true`、item list、rotate、seed；TA agents 照官方 casting 規則入場。
- 一個指令完成：materialize → `--mock-llm --dry-run` → 比對預期座位（B0–B3 × 3 複本：P1 = 12 + 3 TA = 3 個市場、P2 = 12 + 3 TA = 2 個市場）→ 不符即失敗。
- Mock 完整執行模式（`--mock-llm`）：寫出 run 目錄與 run manifest（01），manifest 中記錄 agent → variant／replica／persona hash／LoRA hash 對照。
- 可選擇以腳本對手（`policies.py`）取代 TA LLM 的穩健性模式（M5 用）。
- 把一份小型 mock run 目錄存成測試 fixture（大小控制在可進 repo 的範圍）。

**不包含**：vLLM 啟動與 Colab（09）；分析（04）。

**檔案歸屬（獨占）**：研究套件的 materializer 模組、materialize 產物的輸出目錄（應 gitignore）、mock run fixture 目錄。

## Acceptance Criteria
- [x] 範例 B0–B3 config 在 P1、P2 的 dry-run 座位符合上述數字；故意改成錯誤複本數時檢查失敗。
- [x] 產生的 `agent.yaml` 只有 `reasoning: false`；persona 經 hash 驗證與登記一致。
- [x] TA 的 `configs/*.yaml` 未被修改，所有變更只存在於副本。
- [x] Mock 完整執行產生含 `transcript.jsonl`（`inference.jsonl` 見未解問題 1）、`scores.jsonl`、`economy_stats.json`、`agents.jsonl`（及 `events.jsonl`）的 run 目錄與 manifest。
- [x] 腳本對手模式可在 mock 下跑完。
- [x] Fixture 已提交，可被 pytest 使用。

## 所需讀取的文件
- `README.md`、`docs/CONFIG.md`、`configs/economy.yaml`、`configs/models.yaml`
- `adlmarket/casting.py`、`adlmarket/setups.py`、`adlmarket/cli.py`（座位與 `--dry-run`／`--mock-llm`／`--resume`）
- `agents/example_student/`、`agents/_ta/`
- `refine-logs/EXPERIMENT_PLAN.md` §3.4
- Ticket 01 的 config／manifest 介面

## 測試及驗證方式
- pytest（CPU）：materialize 結果結構、座位比對成功與失敗案例、引擎設定檔未被改動（比對 hash）。
- 整合：mock 完整 run（對應 tracker R000），檢查輸出目錄齊全。


## Comments

### 實作摘要（03 完成）

**位置**：`adlresearch/materialize.py`（未改 01／02 模組、`__init__.py`、pyproject）；測試 `tests/test_materialize.py`（9 項）；fixture `tests/fixtures/mock_run_p1/`（2.3 MB，由 `python tests/fixtures/make_mock_run.py` 重產）。產物：`materialized/<run_id>/`、`runs/<run_id>/`（皆 gitignore）。

**公開介面**（`from adlresearch import materialize as mz`）
- 指令：`python -m adlresearch.materialize experiments/R000_seller.yaml [--repeats 1] [--opponents ta|scripted] [--expect-students 12] [--dry-run-only] [--runs-dir runs]`；內部先跑 `check_launch`，再 materialize → dry-run 座位比對 → mock 完整執行。失敗回傳 1 並印 `FAILED: ...`。
- `materialize(cfg, plan, repo_root=, out_root="materialized", repeats=1, opponents="ta") -> Materialized`（`.agents`：每個學生 agent 資料夾一筆 `{owner, agent_id, variant, replica, role, folder, persona_hash, lora_hash}`；`.economy_path`）。
- `expected_seats(m, students=None)`、`check_seats(m, dry_run_stdout, expected)`、`parse_plan(stdout)`、`dry_run(m, expected=None)`（不符 → `SeatMismatch`，`.problems`）、`run_mock(m, plan, runs_dir=)` → `runs/<run_id>/`、`run_all(cfg, plan, ..., mock_run=True, expect_students=None)`。
- `--expect-students`／`students=`：把「設計預期人數（12）」與 config 實際值分開，複本數打錯才擋得住（只靠 config 推導預期會恆成立）。

**設計決定（請留意）**
1. agent 資料夾 `materialized/<run_id>/agents/<variant>_r<k>/<role>/`；引擎 owner＝`B0_r1`，agent id＝`B0_r1_seller_p1`（個別對照見 manifest 的 `agents`）。LoRA 以硬連結（失敗則複製）放入 `checkpoint/`；複製後重算 hash，與 `check_launch` 的雜湊不符即報錯。persona 寫成 `persona_1..3.md` 三份相同內容（1·1·1），`agent.yaml` 只有 `reasoning: false`。
2. economy 副本設 `personas_per_student: 1`（只有 persona_1 上場）。**若維持官方預設 3，12 個 agent 會變 36 個 seller + 3 TA = 8 個市場**，與計畫 §3.4 的「12 + 3 = 3 市場」不符；實測 1 才得到 P1=3、P2=2 市場。（正式評分時學生 3 個 persona 都會上場，此為本研究評估的刻意簡化。）
3. 副本另設 `market_count: max`、`save_trajectories: true`、`rotate`／`seed`／item list（取自 config）、`repeats`（預設 1，可調）；其餘沿用 `configs/economy.yaml`。引擎只能用 repo 相對路徑、cwd 為 repo 根，所以 materialize 輸出須在 repo 內（`out_root` 禁絕對路徑與 `..`）；引擎寫入 `results/`，完成後搬到 `runs/<run_id>/` 並寫 `manifest.json`（status `mock`，含 `agents`、`opponents`、`repeats`、`economy_config` 與副本 hash）。
4. 腳本對手：TA 兩側都換成 `policies.py` 的 3 個腳本 agent（seller: zi/markup/list；buyer: zi/greedy/bargain；id `ta_<strategy>`）。mock 下可跑完（測試涵蓋）。
5. 座位檢查解析 `--dry-run` 輸出的市場列表：市場數、每個學生 agent 每 economy 恰一席、seller 市場恰 5 人、TA 席位（seller 恰 3；buyer 市場另有不計分的 TA 補位）。

### 測試指令
```
python -m pytest tests/test_materialize.py   # 9 passed（含 P1/P2 座位、複本數錯誤、TA configs hash 不變、ta/scripted mock run、fixture）
python -m pytest                              # 全套 90 passed
```
測試用 `tmp_path` 內的替身檔（example 的 identity adapter／persona 複本）代替尚不存在的 B1–B3 persona 與 Official-SFT checkpoint，沒有放進正式位置。

### Fixture（給 04／05）
`tests/fixtures/mock_run_p1/`（2.3 MB）：P1、B0+B1 各 1 複本 + 3 TA anchors、rotate 關、1 個市場 `markets/e0_m0/`。含 `manifest.json`（本機路徑已清成 `<repo>`／`<standins>`）、`scores.jsonl`、`economy_stats.json`、`standings.json`、`summary.json`、`config.yaml`、`metadata.json`、`plan.json`，及 `markets/e0_m0/{transcript.jsonl, agents.jsonl, events.jsonl, final.json, scores.json, stats.json}`（已刪 `transcript.md`）。

### 未解問題
1. **mock 模式不產生 `inference.jsonl`**：引擎只在真實 LLM 呼叫時寫它（`engine._log_call`），mock 的 scripted 路徑不寫。因此 fixture 沒有 `inference.jsonl`，04 的格式面指標（no_call、截斷等）無法用此 fixture 測；需要的話請 04 自建 synthetic 檔（依 `_log_call` 欄位）或等 M1a 的真實輸出。我沒有偽造一份。
2. mock 的 `standings.json` 與 `scores.jsonl` 是 scripted 行為的分數，只能驗格式，數值無研究意義。
3. 範例 `R000_seller/buyer.yaml` 的 B1–B3 仍引用不存在的 persona／checkpoint，所以 CLI 對範例 config 會在 `check_launch` 報 `ArtifactMissing`（預期）；建好後可直接 `python -m adlresearch.materialize experiments/R000_seller.yaml --expect-students 12`。
4. 未 commit（依指示）；`materialized/`、`runs/`、`results/` 為本機產物。

### 追加（主 session，09 的缺口修補）：真實執行模式與續跑
- CLI 新增 `--real`（真實 vLLM，`run_economy.py --launch-vllm`）、`--resume`（續跑同 run_id，隱含 `--real`）、`--no-launch-vllm`。`--dry-run-only` 優先，搭配 `--real` 也只做座位檢查。
- `run_real(m, plan, runs_dir=, resume=, launch_vllm=, engine_flags=, gpu_count=1, heartbeat_s=60)`：每個 run 一份 `runs/<run_id>/manifest.json`，每次執行（首跑、每次續跑）是 `sessions[]` 的一列；頂層 `gpu_h`／`wall_time_s` 為加總，帳本因此算入整個 run（含中斷的 session）。manifest 在 vLLM 啟動**前**先寫一次，執行中每 60 秒重寫，Colab 斷線最多少記一分鐘；上次停在 `running` 的 session 於續跑時改標 `lost`。`engine_out`（引擎的 `results/run_economy_*`）記在 manifest，續跑時自動帶入 `--resume`，不需手填路徑。完成後把引擎輸出複製進 `runs/<run_id>/`（原資料夾保留供續跑）。
- 續跑拒絕：無 manifest、已 completed、config hash 改變、`engine_out` 不存在。
- `BudgetLedger(..., exclude_run_ids=())`（01 模組的小改動）：續跑時排除本 run 已花的時數，避免與宣告預算重複計算。
- GPU-h = 牆鐘時間 × `gpu_count`（預設 1），含 vLLM 啟動載入時間。
- 測試：`tests/test_materialize.py` 新增 3 項（以引擎 `--mock-llm`、不啟 vLLM 走同一條真實路徑：session manifest、模擬斷線後續跑累加、`--dry-run-only` 不執行）。全套 103 passed。真實 vLLM 路徑仍需在 Colab GPU 實測（M1a）。
