# 01: 研究套件骨架、Experiment Config 與 Run Manifest

**Status:** resolved
**Blocked by:** None (can start immediately)
**平行：** Wave A，可與 06 同時進行（不共用檔案）
**Spec：** `.scratch/round1-research-infra/spec.md`（Experiment Configuration、Reproducibility、Implementation Decisions「Run manifest」「Experiment config」）

## Objective
建立不提交的本地研究套件與測試環境，讓後續所有 ticket 都有共用的 experiment config schema、run manifest、雜湊工具、GPU-h 預算帳本與凍結物登記表。

## Scope
**包含**
- 獨立於 `adlmarket` 的研究套件骨架（可 `pip install -e .` 一起安裝）與 pytest 設定（CPU-only、不需網路）。
- Experiment config 載入與驗證：每個 Run ID 一份 YAML；必填 `run_id, milestone, hypothesis, baseline, variables, metrics, compute_budget_gpu_h, success_criteria, role, phase, item_list, rotate, seed, variants[]`；variant = `{name, lora_ref, persona_ref, replicas}`。缺欄位即報錯。
- 雜湊工具：檔案／目錄 content hash（persona、LoRA safetensors、item list、config）。
- Run manifest 寫入器：git commit + dirty flag、config hash、各引用物 hash、seeds、套件版本、GPU 型號（可為 none）、wall time、GPU-h。
- GPU-h 預算帳本：從所有 manifest 累計；當 config 宣告的預算超過剩餘額度（round 上限 25 GPU-h，可設定）時拒絕啟動。
- 凍結物登記表格式：記錄凍結物（persona、holdout item list）的路徑與 hash；引用凍結物時 hash 不符即中止；標記為 holdout 的 item list 必須在 config 中明確 opt-in 才能使用。
- 一份 B0–B3 的範例 experiment config（對應 tracker R000）。

**不包含**：item list 生成（02）、agents 目錄產生（03）、任何 `training/` 內容。

**檔案歸屬（獨占）**：研究套件的核心模組（config／manifest／hash／budget／registry）、`pyproject.toml`、測試設定與共用 fixtures 目錄。其他 ticket 不得修改 `pyproject.toml`；若需新增依賴，在自己的 ticket 留言請 01 的負責人處理，或於 01 完成後以獨立小改動提出。

## Acceptance Criteria
- [x] `pip install -e .` 後研究套件可被 import，且不影響 `adlmarket` 與 `run_economy.py` 原有行為。
- [x] 缺少任一 AGENTS.md #4 必填欄位的 config 被拒絕，錯誤訊息指出欄位名稱。
- [x] 同一輸入的 content hash 在不同機器／不同次執行一致。
- [x] Manifest 含上列全部欄位；repo 有未提交變更時 dirty flag 為 true。
- [x] 帳本在累計 + 宣告 > 上限時拒絕，並回報剩餘額度。
- [x] 凍結物 hash 不符時中止；holdout item list 未 opt-in 時拒絕。
- [x] 範例 B0–B3 config 通過驗證。
- [x] TA 引擎檔案（`adlmarket/`、`configs/`、`run_*.py`、`scripts/check_submission.py`）無任何修改。
- [x] `.gitignore` 加入 materialize 產物、`handin/`、本地 run 目錄等不應提交的路徑（之後其他 ticket 不再修改 `.gitignore`，有需要時在此 ticket 補上）。

## 所需讀取的文件
- `.scratch/round1-research-infra/spec.md`
- `refine-logs/EXPERIMENT_PLAN.md`（§3 四組定義、§4 資料切分、§6.4 預算）
- `refine-logs/EXPERIMENT_TRACKER.md`（Run ID 格式）
- `AGENTS.md`（#4、#6、#10）
- `pyproject.toml`、`docs/CONFIG.md`

## 測試及驗證方式
- pytest 單元／行為測試：合法與不合法 config、hash 穩定性、dirty flag（在暫存 git repo 中驗證）、帳本超額拒絕、凍結物竄改後中止、holdout 未 opt-in 拒絕。
- 全部在本機 CPU 執行，無 GPU、無網路。

## Comments

### 實作摘要（01 完成）

**位置**：套件 `adlresearch/`（repo 根目錄，已加入 `pyproject.toml` 的 `packages.find.include`）；測試 `tests/`；範例 config `experiments/R000_seller.yaml`（run_id R000，P1）與 `experiments/R000b_buyer.yaml`（run_id R000b，P2）；`.gitignore` 已補 `/runs/ /materialized/ /handin/ /experiments/_local/ /drive/ /data/ /hf_cache/ /checkpoints/ *.safetensors *.pt *.bin *.zip`。
**注意**：`pyproject.toml` 的 `[tool.pytest.ini_options]` 設 `testpaths=["tests"]`（只跑 `tests/`；06 的 `training/tests/` 要另外指定路徑）。`pyproject.toml` 其餘（name、依賴）未動。

**公開介面（`from adlresearch import ...`）**
- `load_config(path) -> ExperimentConfig`、`parse_config(dict)`、`config_hash(cfg)`（對驗證後內容做 canonical JSON，與 YAML 排版／註解無關）。欄位：`run_id`（`R\d{3}[a-z]?`）、`milestone, hypothesis, baseline, variables[], metrics[], compute_budget_gpu_h, success_criteria, role(seller|buyer), phase(1|2), item_list, rotate, seed, variants[]`，另有選填 `allow_holdout`（預設 false）。`variants[]` = `{name, lora_ref, persona_ref, replicas>=1}`。`item_list / lora_ref / persona_ref` 是 `ArtifactRef{path, sha256?}`，YAML 可寫成純字串（＝path；也可寫 registry 名稱）。多餘欄位、重複 variant 名稱皆拒絕。缺欄位 → `ConfigError`，訊息與 `.fields` 含欄位名（巢狀如 `variants.0.replicas`）。
- 雜湊：`hash_file / hash_dir / hash_path / hash_obj / hash_bytes`，輸出 `"sha256:<hex>"`。文字類副檔名（md/txt/yaml/json/jsonl/py/sh…）先把 CRLF 正規化成 LF；目錄雜湊＝排序後的（相對 POSIX 路徑, 檔案雜湊），與路徑／mtime 無關。
- `FrozenRegistry(file, base_dir=None)`：JSON 檔（建議 `experiments/frozen_registry.json`，可提交），`.register(name, path, kind, holdout=False)`（同名不同內容拒絕＝凍結不可變）、`.verify(name)`、`.find(name_or_path)`。
- `BudgetLedger(runs_dir, limit_gpu_h=25.0)`：遞迴掃 `runs_dir/**/manifest.json`（須含 `schema == "adlresearch.manifest/1"`）累計 `gpu_h`；`.spent() .remaining() .check(declared)`（超額 → `BudgetExceeded`，帶 `.remaining`）。失敗的 run 的 GPU-h 也算。
- `check_launch(cfg, ledger=, registry=None, base_dir=".") -> LaunchPlan`：開跑前的總閘門，順序：holdout opt-in（registry 標記 holdout，或檔案內容雜湊等於任何 holdout 條目——改名複製也擋）→ 凍結／pin 雜湊（不符 `FrozenArtifactMismatch`、不存在 `ArtifactMissing`）→ 預算。回傳 `plan.artifacts`（`{"item_list"|"B0.lora"|"B0.persona"...: {path, sha256, frozen_as?}}`）與 `remaining_gpu_h`。
- `build_manifest(cfg, repo_dir=, artifact_hashes=plan.artifacts, wall_time_s=, gpu_h=, gpu_model=, extra_hashes={"data_hash":...}, status=)` → dict；`write_manifest(run_dir, manifest)` 寫 `run_dir/manifest.json`。欄位：`git_commit, git_dirty, config_hash, config, artifact_hashes, extra_hashes, seeds, package_versions, gpu_model(可為 None), wall_time_s, gpu_h, status, started_at, written_at`。`adlresearch.manifest.detect_gpu()` 可取 GPU 名稱（無 nvidia-smi 回 None）。
- 錯誤階層：全部繼承 `ResearchError`。

**給下游**：02 用 `FrozenRegistry.register(..., kind="item_list", holdout=True)` 凍結 H1–H3；03 讀 `cfg.variants` 並以 `check_launch` 的 `plan.artifacts` 取得雜湊；10 呼叫 `build_manifest/write_manifest`，`runs_dir` 預設建議 `runs/`（已 gitignore）。

### 測試指令
```
python -m pytest            # 42 passed，CPU-only、無網路
```
（本機 `python` 在 Git Bash 會先抓到 msys 版；我用的是 `C:\Users\maurice\AppData\Local\Programs\Python\Python312\python -m pytest`。）

### 未解問題
1. `pip install -e .` 會連同 `vllm==0.25.1` 等 TA 依賴一起裝，Windows 本機無法完整安裝；我用 `pip install -e . --no-deps` 驗證 import。建議在 Colab 才用完整安裝。
2. `git_dirty` 把「未追蹤檔案」也算 dirty（較誠實）；目前本機 repo 因 `.scratch/`、`docs/` 等未提交而恆為 true，Colab 乾淨 clone 才有意義。若要只看已追蹤檔案，改 `manifest.git_state` 一行即可。
3. 範例 config 的 Strategy v1 persona（`personas/strategy_v1_*.md`）與 Official-SFT checkpoint（`checkpoints/official_sft/*`）尚不存在，所以 `check_launch` 對範例 B1–B3 目前會報 `ArtifactMissing`（預期行為；schema 驗證已通過）。B0 的 identity adapter 與 persona 存在。
4. `pyproject.toml` 的 `training/tests/`（06）不在預設 `testpaths`；若要統一請由 06 或使用者決定。
