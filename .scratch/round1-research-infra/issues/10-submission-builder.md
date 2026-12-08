# 10: Submission Builder

**Status:** resolved
**Blocked by:** 01
**平行：** Wave B，可與 02、03、07 同時進行
**Spec：** 官方 Submission Format（stories 75–80）

## Objective
一個指令從 repo 組出官方 `<student_id>.zip`，並以官方 `check_submission.py` 驗證；越早以 identity adapter 跑通，越早排除提交路徑的風險。

## Scope
**包含**
- 依 `docs/SUBMISSION.md` 組出 `handin/<student_id>/{training, agents/seller, agents/buyer}` 並打包。
- 排除：`__pycache__`、`*.pyc`、`__MACOSX`、`.DS_Store`、base model、tokenizer、中間 checkpoint、非 adapter 權重。
- 拒收：任何 hash 與 `agents/_ta/` 或已下載 TA LoRA 相同的權重。
- 檢查：persona ≤ 8,000 字元、至少前三個存在（不足時警告將由 persona 1 補位）、`agent.yaml` 只含 `reasoning`。
- 可選：比對 adapter hash 與指定的最終 manifest，不符即中止。
- 最後執行官方 `check_submission.py`，失敗即中止並顯示其輸出。
- Dry-run 模式：用 `example_student` 的 identity adapter 與 persona 組一個暫時 student ID 驗證整條路徑。

**不包含**：填寫 `training/README.md`（11）；實際提交到 NTU COOL。

**檔案歸屬（獨占）**：研究套件的 submission 模組與其測試。`handin/` 的 gitignore 由 01 負責，本 ticket 不修改 `.gitignore`。

## Acceptance Criteria
- [x] Dry-run 產生的 zip 結構與 `docs/SUBMISSION.md` 一致。
- [x] 違規案例（persona 超過 8,000 字元、rank 64 adapter、含 TA 權重、`agent.yaml` 多欄位、含 `__pycache__`）全部被拒絕或排除。
- [x] Builder 會呼叫官方 checker 並傳遞其結果；README 未填寫時 checker 的拒絕訊息會被顯示（預期行為，直到 11 完成）。
- [x] 未修改 `scripts/check_submission.py`。

## 所需讀取的文件
- `docs/SUBMISSION.md`、`scripts/check_submission.py`
- `agents/example_student/`、`agents/_ta/`、`scripts/download_ta_loras.py`
- `training/README.md`
- Ticket 01 的 hash／manifest 介面

## 測試及驗證方式
- pytest（CPU）：在暫存目錄建立合法與違規的 repo 狀態，驗證輸出 zip 內容與拒絕行為；以 subprocess 呼叫官方 checker。

## Comments

### 實作摘要（10 完成）

**位置**：`adlresearch/submission.py`（未改 `__init__.py`，故以 `python -m adlresearch.submission` 或 `from adlresearch.submission import ...` 使用）；測試 `tests/test_submission.py`（18 個）。

**使用方式**
```
python -m adlresearch.submission --dry-run                       # example_student + 暫時 ID "dryrun" → handin/dryrun.zip
python -m adlresearch.submission --student-id r13922001          # 讀 agents/r13922001/{seller,buyer} 與 training/
python -m adlresearch.submission --student-id r13922001 --manifest runs/final/manifest.json
# 選項：--repo --out-dir（預設 <repo>/handin）--agents-dir
```
流程：pre-flight（persona 長度／前三個存在／agent.yaml 只含 reasoning／TA 權重 hash／選用 manifest）→ staging `handin/<id>/` → 確定性 zip（排序、固定時間戳）→ subprocess 呼叫官方 `scripts/check_submission.py`。任何失敗回傳 exit 1；checker 失敗時**刪除 zip** 以免誤交（staging 保留）。

**Dry-run 結果**：官方 checker 只回報 `training/README.md: fill in the title / author` 兩個 ERROR（預期，待 ticket 11），builder 判定 `DRY-RUN OK` 並明確標示；其他項目（layout、LoRA、persona、`load_agent`）全過。若出現「非 README」的 ERROR 則視為失敗。

**公開介面**
- `build_submission(student_id, *, repo=".", out_dir=None, agents_dir=None, training_dir=None, manifest=None, dry_run=False, run_official_checker=True, checker=None, ta_hashes=None) -> BuildResult`（`.ok .zip_path .staging_dir .warnings .excluded .adapter_hashes .checker(.returncode/.output/.error_lines)`）；違規 raise `SubmissionError`（`.problems` 為全部原因，繼承 `ResearchError`）。
- `main(argv) -> int`、`exclusion_reason(rel_path)`、`ta_weight_hashes(repo)`、`check_role_source(folder, role)`、`load_manifest_expectations(path)`、`write_zip`、`run_checker`。
- Manifest 格式（比對 adapter hash）：`{"seller": "sha256:..", "buyer": ".."}`，或 `{"adapters": {...}}`，或 01 的 run manifest 內 `artifact_hashes["seller.lora"|"buyer.lora"]`（值可為字串／`{sha256}`／清單）。比對對象：`adapter_model.safetensors` 的檔案 hash 或 `checkpoint/` 目錄 hash（`adlresearch.hashing`），任一相符即可。

**排除規則（training/）**：`__pycache__ *.pyc __MACOSX .DS_Store Thumbs.db .ipynb_checkpoints .cache/（含 training/.cache/）.pytest_cache .git .venv wandb`、`checkpoint-N/ global_step*/ step*/` 目錄、所有權重副檔名（safetensors/bin/pt/pth/ckpt/gguf/onnx/h5/npz）、safetensors index、tokenizer 檔（tokenizer*.json、vocab.json、merges.txt…）、巢狀 zip。agents 只複製 `checkpoint/{adapter_config.json, adapter_model.safetensors}`、`persona_*.md`、`agent.yaml`。排除清單會印出。

**TA 權重**：對 `agents/_ta/*/checkpoint/adapter_model.safetensors` 計 sha256；兩個 agent 的 adapter、以及 training/ 中被排除的權重檔，只要 hash 相同即拒收。TA 權重不在本機時只警告「無法驗證」。

**`training/tests` 判斷：隨提交**。理由：屬於「all the code you used」的一部分（資料審核邏輯的驗證），體積小（fixture 僅 sample.jsonl）；排除它沒有任何好處，而助教重現時看得到測試反而加分；若 fixture 日後變大再用 `exclusion_reason` 加規則。

**測試指令**
```
C:\Users\maurice\AppData\Local\Programs\Python\Python312\python -m pytest tests/test_submission.py   # 18 passed
python -m pytest                                                                                      # 全綠（本 session 結束時 80 passed）
```
測試涵蓋：合法結構、排除規則、persona 8001／8000 字元、前三個不足警告、agent.yaml 多欄位、rank 64（經官方 checker 拒絕且 zip 被刪）、TA hash（注入）、manifest 吻合／不符／缺角色、README 未填訊息、dry-run CLI、zip 確定性。未修改 `scripts/check_submission.py`、`.gitignore`、`pyproject.toml`。

### 未解問題
1. rank 與「只含 LM 層」由官方 checker 判定（builder 不重複實作），所以違規時 zip 先建後刪；若需要更早失敗可複製 `lora_tensor_rank` 邏輯。
2. 官方 checker 需在能 import `adlmarket`、`yaml` 的環境執行（以 `sys.executable` 呼叫）；Colab 需 `pip install -e .`。
3. Manifest 格式為本 ticket 暫定（上列），ticket 11/最終凍結流程若產出不同格式需調整 `load_manifest_expectations`。
4. `agents/<id>/` 中的 `persona.md`（單數）不會被複製；官方只認 `persona_N.md`（單檔 fallback 僅在無 persona_* 時），builder 要求 `persona_N.md`。
5. 尚未 commit（依指示）。
