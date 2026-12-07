# 06: 官方資料下載、驗證、稽核 ＋ download.sh ＋ 00_data_audit Notebook

**Status:** resolved
**Blocked by:** None (can start immediately)
**平行：** Wave A，可與 01 同時進行（不共用檔案）
**Spec：** Dataset Loading & Validation（stories 1–10）、Reproducibility（story 71）

## Objective
讓 `miulab/ADL26W-final-train` 能以固定版本、無憑證的方式下載，並產出驗證與稽核報告，作為 M0 gate（tracker R002）的工具。

## Scope
**包含**
- `training/download.sh`：從公開 HF 下載 dataset（釘住 revision）與 base model `Qwen/Qwen3.5-4B`；可指定快取目錄（Colab 指向 Drive）；不需要任何 token。
- 資料載入：依 role 讀取；記錄 revision。
- 驗證：schema（`id, role, tools, messages, outcome{...}`）；回報每 role 數量（預期 ≈ 1,208／1,091）與無效記錄及原因。
- 稽核：套用 Qwen3.5 chat template 後的 token 長度分布（P50／P95／max，分 role）；assistant tool call 是否符合推論時 `qwen3_coder` 格式；system prompt 是否含舊規則、persona；是否含 thinking 內容；outcome 分布；`id` 能否推得 episode 分組。
- 報告輸出為 JSON + markdown。
- `notebooks/00_data_audit`：CPU runtime；git clone 指定 commit → 安裝 → `download.sh`（只抓資料，可跳過模型）→ 執行稽核 → 存報告到 Drive。

**不包含**：任何資料轉換或切分（07）；實際在完整資料上執行稽核屬實驗 R002，不屬本 ticket。

**檔案歸屬（獨占）**：`training/` 下的資料載入／驗證／稽核模組、`training/download.sh`、`notebooks/00_data_audit`。`training/` 內程式必須能在不依賴研究套件的情況下執行（提交物需自足）。

## Acceptance Criteria
- [x] `bash training/download.sh` 在無 HF token 的環境可完成，且 revision 寫入輸出紀錄。
- [x] 驗證器在含壞記錄的 fixture 上正確列出原因，不中斷。
- [x] 稽核報告包含上列所有項目；`qwen3_coder` 比對能區分「相符」「不相符」兩種 fixture。
- [x] Notebook 只含參數、安裝、呼叫與 Drive I/O，沒有稽核邏輯。
- [x] `training/` 內不 import 研究套件。

## 所需讀取的文件
- `docs/research/PROBLEM_ANALYSIS.md` §6
- `refine-logs/EXPERIMENT_PLAN.md` §5 M0 第 3 點、§6.5
- `training/README.md`（模板問題 1、3、4）、`docs/SUBMISSION.md`
- `adlmarket/serving.py`、`configs/models.yaml`（tool parser、chat template）
- `pyproject.toml`（可用套件版本）
- HF dataset card：`miulab/ADL26W-final-train`

## 測試及驗證方式
- pytest：使用 repo 內的小型手工 fixture（含壞記錄、超長記錄、兩種 tool-call 格式），測驗證與稽核輸出；不連網。
- 手動：在 Colab CPU runtime 跑一次 notebook，確認可下載並產出報告（此即 R002 的執行入口）。


## Comments

### 實作摘要（Sonnet 5.5，未 commit）
新增檔案：`training/download.sh`、`training/marketdata/`（`loading.py`、`validation.py`、`qwen3_coder.py`、`audit.py`、`report.py`、`cli.py`）、`training/tests/`（`conftest.py`、`make_fixtures.py`、`fixtures/sample.jsonl`、`test_data_audit.py`）、`notebooks/00_data_audit.ipynb`。`training/` 僅依賴標準函式庫（parquet 需 pyarrow、精確 token 數需 transformers，皆為 optional 且延遲 import），不 import 研究套件（有測試把關）。

### 用 huggingface-datasets skill 實際查到的 schema 與 tool-call 格式
- 單一 config `default`、單一 split `train`、2299 列；parquet 一個檔 `data/train-00000-of-00001.parquet`（87,733,052 bytes，sha256 `85e4824b…dfa815`）；dataset sha（釘住的 revision）= `fa0f94cff3eeed5bc54da597ad5c2a45ef491e45`（lastModified 2026-11-08）；公開、非 gated。Base model `Qwen/Qwen3.5-4B` revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`。
- 欄位：`id`(str，形如 `cedf-31328e9b`＝`<4 hex>-<8 hex>`)、`role`(seller|buyer)、`tools`(list of OpenAI `{type:function, function:{name,description,parameters{type,properties(json),required,additionalProperties}}}`；buyer 6 個、seller 5 個工具)、`messages`(list of json)、`outcome{end,price,qty,profit,seller_turns_used,buyer_turns_used}`（不適用的 turns 欄為 null）。
- messages（抽樣 10 列，僅為格式確認，非正式稽核）：`system` / `user`（JSON 字串 observation）/ `assistant` / `tool`。assistant **為 OpenAI 結構化形式**：`content: null` + `tool_calls:[{id:"call_N", type:"function", function:{name, arguments:<JSON 字串>}}]`，tool 訊息帶 `tool_call_id`。**不是** qwen3_coder XML 文字；轉換為 `<tool_call><function=…><parameter=…>` 需先 `json.loads(arguments)`（Qwen chat template 需要 dict）。
- 抽樣中另見：部分 assistant 訊息有 `reasoning_content`（43 則中 ~4+39 約 14%，樣本內）；少數 assistant 帶非空 `content`（11 則）；部分 assistant 訊息有額外欄位 `train: false`（5 則，疑似逐訊息的 loss 開關——**07 必須決定是否尊重它**）。
- system prompt 含 `<<<PERSONA_SECTION>>>…<<<END_PERSONA_SECTION>>>`，抽樣內容含 buyer 卡特爾（cartel 70% cap）persona；歷史視窗字樣 buyer 樣本為「last 12 turns」、seller 樣本為「last 6 turns」（即確有舊規則混入）。buyer 首輪 cash≈$150（舊預算）。buyer 軌跡 144 則訊息（48 turns）、seller 27 則。
- `id` 前綴（`cedf`、`92dc`）在抽樣中跨多列共用 → 可能為 episode/市場分組，**待 R002 全量確認**。
- 本地用 `download.sh` 實際抓完整 parquet 驗證 sha256 成功，並用 `load_records(max_records=3)` 驗證能讀（tool_calls 保持結構化）。**未**對全量跑 validate／audit。

### 公開介面（給 ticket 07；從 `training/` 目錄或 `PYTHONPATH=training` 使用）
```python
from marketdata import (load_records, read_download_manifest, validate_records, audit_records,
    check_tool_calls, render_tool_call, parse_qwen3_coder, classify_content,
    make_hf_token_counter, approx_token_counter, write_report, render_markdown)
records = load_records(path, role=None, max_records=None)  # path = parquet/jsonl 檔或資料夾；messages/tools 的 JSON 字串已解碼；不丟棄、不轉換
manifest = read_download_manifest(path)                    # download.sh 寫的 download_manifest.json（含 dataset_revision）
rep = validate_records(records)                            # ValidationReport(.valid/.invalid[{index,id,reasons}]/.reason_counts/.valid_role_counts/.to_dict())
checks = check_tool_calls(record)                          # list[ToolCallCheck(message_index, function, form, ok, problems)]；form∈structured|qwen3_coder_xml|hermes_json|other_embedded|none
render_tool_call(name, args_dict)                          # 推論時 qwen3_coder XML 形式（07 轉換時使用）
audit = audit_records(records, token_counter=make_hf_token_counter(tok), manifest=manifest, validation=rep)  # dict
write_report(audit, out_dir)                               # data_audit.json + data_audit.md
```
稽核 dict 的 key：`tokens.per_role.<role>{n,min,p50,p95,max,over}`、`tool_call_format.{seller,buyer,_verdict,_conversion_needed}`、`system_prompt.<role>{history_window_turns,records_with_old_history_window,persona_section,first_observation_cash}`、`thinking.<role>{with_reasoning_content,with_think_tags_in_content,with_nonempty_content,train_false,…}`、`outcomes.<role>`、`episodes{groups,group_size,grouping_feasible,…}`。判準：`qwen3_coder` 「相符」＝結構化 call 的 arguments 可解析為物件、函式名／必填／型別符合 tools schema、render→parse 往返一致，或 content 內已是 qwen3_coder XML；其餘（Hermes JSON、非 JSON arguments、未知函式、型別錯、無 tool call）為「不相符」。CLI：`cd training && python -m marketdata.cli {validate|audit} --data <dir> --out <dir> [--tokenizer Qwen/Qwen3.5-4B --tokenizer-revision <sha>] [--max-records N]`。下載：`bash training/download.sh [--cache-dir DIR] [--skip-model] [--skip-data]`（寫 `DIR/download_manifest.json`；`ADL_CACHE_DIR` 環境變數亦可）。

### 測試指令
```
py -3.12 -m pytest training/tests      # 8 passed，不連網；fixture 由 training/tests/make_fixtures.py 產生
```
註：`pyproject.toml` 的 `testpaths = ["tests"]` 只含 01 的測試，故需明確指定 `training/tests`；若要 `pytest` 一次跑全部，建議 01 / 使用者把 `testpaths` 改為 `["tests", "training/tests"]`（我未改 pyproject）。

### 未解問題 / 給後續
1. 全量稽核（R002）尚未執行：`qwen3_coder` 實際不相符比例、token P95/max、舊規則（history 12）與 persona 的比例、`train:false` 的含義、id 前綴是否真為 episode 皆待 R002。
2. 依賴：notebook 只裝 `pyarrow`、`transformers==5.22.1`、`huggingface_hub`（不 `pip install -e .`，避免 vllm）；`download.sh` 下載模型需 `huggingface_hub`（已在 Colab 常見環境；未實測模型下載，僅實測資料下載）。
3. Notebook 的 `REPO_URL`／`COMMIT` 為佔位符，執行前須填入；Colab 實跑未驗證（需使用者手動，即 R002）。
4. `apply_chat_template` 路徑（`make_hf_token_counter`）只以 fake 設計撰寫、未用真實 Qwen3.5 tokenizer 驗證（無 transformers 於本機）；第一次 R002 時請留意 template 對 `reasoning_content`／tool 訊息的處理，並考慮與 07 共用同一份轉換函式。
5. 07 需決定：`reasoning_content` 與 `train:false` 的處理、persona section 是否保留／替換、舊規則記錄是否保留（規格禁止策略過濾，但格式轉換與 loss mask 仍需依此決定）。
6. `.gitignore` 的 `/data/` 僅忽略根目錄；`download.sh` 預設快取 `training/.cache`（相對於執行目錄），建議使用者視需要將 `.cache/` 加入 `.gitignore`。
