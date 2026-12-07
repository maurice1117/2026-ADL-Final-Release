# 07: 資料前處理

**Status:** resolved
**Blocked by:** 06
**平行：** Wave B，可與 02、03、10 同時進行
**Spec：** Data Preprocessing（stories 11–18）；`refine-logs/EXPERIMENT_PLAN.md` §4、§6.3

## Objective
把驗證過的官方軌跡轉成可直接 SFT 的 seller／buyer 資料集，且只做格式層面的處理，使 B2 與 B0 的差異只來自「官方資料本身」。

## Scope
**包含**
- 依 role 切成 seller、buyer 兩份。
- 決定性 95/5 train/val 切分（seed 0）；若 06 稽核顯示 `id` 可推得 episode，則按 episode 分組切分，否則按記錄切分並在統計中註明。
- Tool-call 格式轉換：僅在稽核顯示與 `qwen3_coder` 不符時啟用（設定旗標控制），轉換次數寫入統計。
- 超長樣本：保留 system prompt，從前端依 turn 邊界截斷到 max_len（由設定提供，預設依 M0 的 P95，上限 16k）。
- Loss mask 只覆蓋 assistant token。
- 輸出統計（保留／截斷／丟棄數、每樣本 token 數）與 data hash。

**不包含**：任何策略過濾、改寫、重新加權、自產資料（Out of Scope）。

**檔案歸屬（獨占）**：`training/` 下的前處理模組與其測試（不修改 06 的載入／稽核模組介面；若需要調整，在本 ticket 內一併完成並更新 06 的測試）。

## 使用者決策（2026-12-07，依 R002 稽核結果）
取代上方 Scope 中「超長樣本從前端截斷」一條：
1. **每個 assistant turn 一筆樣本**：prompt＝system prompt＋該 turn 之前、以推論時相同方式呈現的最近 6 個 turns（依 `configs/economy.yaml` 的 `history_turns: 6` 與 `adlmarket/policies.py` 的實際呈現方式），loss 只算該 turn 的 assistant 回應。理由：整條軌跡 P50 27k／38k、P95 125k／175k，約 75–80% 超過 16k；逐 turn 樣本與推論時的輸入一致。仍超過 max_len 的樣本計數並丟棄（不再截斷）。
2. **`train:false`**：遵守——該 turn 不產生樣本／不算 loss，但仍留在後續 turn 的上下文中。
3. **`reasoning_content`**：丟棄，不出現在 prompt 或 target（推論時 thinking 關閉）；`content` 中的 `<think>` 也一併移除並計數。
4. **Persona 段落**：保留原文。**舊 history window（12、4）的記錄**：保留，一律以 6-turn window 重建 prompt；system prompt 文字不改寫，在統計中記錄各 window 的數量。
5. **其他**：丟棄 63 筆 `assistant_empty` 記錄；不合法的 tool call（R002 的 problems，約 0.3%）不產生樣本但保留於上下文；tool call 由 OpenAI 結構化格式轉成 qwen3_coder（只轉格式）；以 `id` 前綴分組切 train/val（先確認前綴與市場對應，並記錄確認方式）。

## Acceptance Criteria
- [x] 相同輸入與設定產生相同的 data hash。
- [x] 同一 episode 的記錄不會同時出現在 train 與 val（啟用分組時）。
- [x] 逐 turn 樣本 ≤ max_len（超長者計數丟棄、不截斷），window 起點落在 turn 邊界、system prompt 保留。
- [x] Loss mask 中非 assistant token 全為忽略值。
- [x] 格式轉換旗標關閉時，輸出的 assistant 內容與原始資料逐字相同。
- [x] 不含任何依 outcome 或策略的過濾邏輯。

## 所需讀取的文件
- `.scratch/round1-research-infra/spec.md`（Data Preprocessing、Out of Scope）
- `refine-logs/EXPERIMENT_PLAN.md` §4、§5 Gate、§6.3
- Ticket 06 的稽核報告格式（以及 R002 的實際稽核結果，若已有）
- `adlmarket/policies.py`（推論時的 6-turn history 呈現方式，作為截斷參考）

## 測試及驗證方式
- pytest（CPU、小型 fixture + Qwen tokenizer 或可替代的小 tokenizer）：hash 決定性、分組切分無洩漏、截斷邊界、loss mask、轉換開關。


## Comments

### 實作摘要（Sonnet 5.5，未 commit）
新增 `training/marketdata/preprocess.py`、`training/tests/test_preprocess.py`（18 個測試）；未改 06 模組與其他任何檔案。僅標準函式庫，tokenizer 為 optional 延遲 import，不 import `adlresearch`／`adlmarket`。依「使用者決策（2026-12-07）」實作：
- 每個 assistant turn 一筆樣本；`train:false`、不合法 tool call（沿用 06 `check_tool_calls`）不產生樣本但留在後續 turn 的上下文；仍超過 `max_len`（預設 16384）者計數丟棄，不截斷。
- 丟棄 `reasoning_content`、`train` 等額外欄位；content 內 `<think>…</think>` 移除並計數。system prompt 原文不動（persona、舊「last 12/4 turns」字樣保留），所有記錄一律以 6-turn window 重建，統計記錄各宣告 window 的數量。
- schema 無效記錄（含 63 筆 `assistant_empty`）整筆丟棄，原因計數入統計；**無任何 outcome／策略過濾**（有測試）。
- 轉換：預設把 `tool_calls[].function.arguments` 由 JSON 字串轉為 dict（Qwen3.5 chat template 即據此渲染成 qwen3_coder XML；轉換次數入統計）；`--no-convert` 時 assistant 的 `content`／`tool_calls` 與原始逐字相同（有測試）。無法解析的 arguments 只出現在不產生樣本的 turn，在後續上下文中以 `{}` 呈現並計數（`tool_calls_neutralised_in_context`）。
- 切分：按 `id` 前綴（`<4 hex>-<8 hex>` 的前段）分組，sha256(seed:prefix) 排序，貪婪選入 val 使比例最接近 5%，分 role 各自切；同前綴絕不跨 train/val。

### 推論 prompt 對齊說明（讀 `policies.py`／`prompts.py`／`economy.yaml`）
推論時每 turn 的 messages＝`[system] + history[-6:]（每個過去 turn 攤平）+ 新 user 觀察`；一個 turn＝`[user(JSON observation), assistant(content 或 null + tool_calls), tool(JSON result)]`（無 tool call 時無 tool 訊息）；tools 以原生 function schema 傳入（非 prompt 文字）；`history_board: full`（過去觀察含 board 原樣保留）；`private_state` 在 observation 內。官方資料實際抽樣 6 筆確認同結構：嚴格 `S(UAT)*`，無 UU/AA/TT，tool 訊息帶 `tool_call_id`，assistant 為 `content:null + tool_calls`（arguments 為 JSON 字串）。`build_sample` 依此組裝，與推論逐訊息對應。
**差異／近似**：(1) 推論時 history 會在 context overflow 時再縮短，訓練固定 6；(2) 推論送 vLLM 的 arguments 為 JSON 字串、由 vLLM 轉 dict 後交 template，訓練端預先轉 dict，渲染結果應相同但**未用真實 Qwen3.5 template 驗證**；(3) 推論 history 中 assistant 的 `content` 為模型輸出文字，訓練資料部分有 `<think>`，已移除；(4) 首幾個 turn 的 window 不足 6（`window_turns_shown` 分布在統計中）。

### 給 08 的公開介面與輸出格式（`cd training && python -m marketdata.preprocess ...`）
```
python -m marketdata.preprocess --data <dir|file> --out <dir> [--max-len 16384] [--window-turns 6] [--no-convert]
    [--val-fraction 0.05] [--seed 0] [--tokenizer Qwen/Qwen3.5-4B --tokenizer-revision <sha>] [--max-records N]
```
輸出：`<out>/{seller,buyer}_{train,val}.jsonl`＋`preprocess_stats.json`。每行是**清理後的完整記錄**（不展開重複 window，避免檔案膨脹）：`{id, role, tools, messages, outcome, history_window_declared, samples:[{turn, n_tokens}]}`；樣本由 `samples` 指到的 turn 即時展開：
```python
from marketdata.preprocess import load_prepared, iter_samples, ChatTemplateTokenizer
recs = load_prepared(out/"seller_train.jsonl")
tok = ChatTemplateTokenizer(hf_tokenizer)            # enable_thinking=False
for rec in recs:
    for s in iter_samples(rec, window_turns=6):      # s: id, messages(prompt), target(assistant msg), tools, turn, window_turns_shown
        enc = tok.encode(s)                          # {"input_ids", "labels"}；labels 僅 target 為真值，其餘 -100
```
`ChatTemplateTokenizer`：prompt＝`apply_chat_template(messages, tools, add_generation_prompt=True, enable_thinking=False)`，完整＝prompt 加 target 後再渲染，completion＝兩者差（去掉結尾換行）；若完整文字不以 prompt 為前綴則丟 `PrefixMismatch`（不靜默）。統計 JSON 含：`invalid_reason_counts`、各 role 的 `samples_kept`／`samples_dropped`（`train_false`／`invalid_tool_call`／`over_max_len`／`irregular_turn`）、`counters`（reasoning/think/轉換/無效 call 問題碼）、`history_window_declared`、`window_turns_shown`、`tokens_per_sample{train,val,all}`、`split`、`prefix_check`、各 split 與總 `data_hash`（含 config 與 dataset revision）。不給 `--tokenizer` 時用 chars/3.5 近似並在 `warnings` 標明——**正式跑務必給 tokenizer**。

### id 前綴確認方式與結果
用 dataset viewer 抽 12 筆（offset 0/300/700/1200/1800/2250）：前綴 `cedf`、`7d31`、`c383`、`92dc` 各自出現在多筆；同前綴常共用同一商品集（cedf 兩筆 P34/P61/P10；7d31 的前兩筆、c383 不同筆則不同），但 `7d31-fe937633` 商品集不同、c383 內亦不同 → **前綴＝同一批生成 run／群組，並非嚴格單一市場**。作為分組鍵偏保守（比單一市場更粗），無洩漏；全量證據由 `preprocess_stats.json` 的 `prefix_check`（每前綴的商品集一致比例）在 Colab 產出。

### 測試指令
```
C:\Users\maurice\AppData\Local\Programs\Python\Python312\python -m pytest            # 全 repo：135 passed
C:\Users\maurice\AppData\Local\Programs\Python\Python312\python -m pytest training/tests  # 26 passed（含 06 的 8 個）
```
另以 06 的 `sample.jsonl` 跑過 CLI 端到端（輸出與統計正常）。未下載完整資料集。

### 未解問題
1. **val 比例粗**：R002 只有 10 個前綴群，分組後最小 val 單位是一整群（約 10%，非 5%），且單群 val 只代表一批 run 的分布。實際比例見統計 `split.val_fraction_actual`；若要更接近 5% 或以更細的鍵分組（例如商品集）需使用者決定。val 僅作 sanity，不用於選模。
2. **真實 Qwen3.5 template 未驗證**：`ChatTemplateTokenizer` 只用假 tokenizer 測；尤其 (a) enable_thinking=False 時 generation prompt 與「完整渲染」的前綴一致性（Qwen3.5 對最後 assistant 可能補 `<think>` 區塊）、(b) tool_calls dict 渲染。一旦 `PrefixMismatch`，需依實際 template 調整 completion 取法。建議 08 的 smoke 先對 ~50 筆斷言。
3. **規模**：全量約數萬個樣本、每個渲染+tokenize 最多 16k token，Colab CPU 上分詞計數可能數十分鐘；可考慮之後加快取，但未實作。
4. 樣本總數、被 max_len 丟棄比例等需 Colab 全量執行才知；若 over_max_len 比例偏高再評估 max_len（上限 16k 的規定未變）。
