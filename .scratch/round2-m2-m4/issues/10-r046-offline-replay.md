# 10: R046 Mechanism-driven 離線重播（M2-diag-c）

**Status:** resolved（2026-12-12 實作完成，CPU 驗證；GPU 執行待使用者寫入 `M2-diag-c: 2.5`）
**Blocked by:** —（GPU 執行另需使用者在 `experiments/lab_caps.yaml` 寫入 `M2-diag-c: 2.5`）
**依據：** Round 2 修訂 §14（全節）、§13.12.1；工具沿用 ticket 07／08 的 `adlresearch/diag.py`、`adlresearch/diag_ctx.py`

研究內容（假說、條件、指標、判斷規則、分支、成本）一律以 §14 為準；本票只寫實作範圍。兩者不一致時以 §14 為準，並回報。

## 定位
- 探索性，看過 R045 後提出；不改 §4、§11.4、§11.6、§13 的門檻或判定。
- 不改市場規則、歷史管理、`score_generation` 的定義；不碰 `adlmarket/`、`configs/`。
- **不讀 R045b**（保留給 LoRA 當 held-out，§14.9）。程式要拒絕以 R045b 為來源。

## What to build

1. **Persona 檔與登記**
   - `personas/r046_b0_q1.md`、`personas/r046_p_ignore.md`、`personas/r046_p_terse.md`：B0 原文 + 一個換行 + §14.3 的附加文字，逐字。
   - 合併版不預先建立檔案：由程式依 §14.6 的通過結果，以固定順序 q1 → ignore → terse 串接，hash 寫入 manifest。
   - hash 寫入 `experiments/frozen_registry.json`（沿用 `registry.py`）。
2. **Context 選取**（`adlresearch/diag_ctx.py` 或新模組 `adlresearch/replay46.py`，只加不改既有行為）
   - 用 `diag.load_contexts` 讀 `runs/R045a` 與 `runs/R011`，只取 focal（`B0_*`）且 `outcome == accepted` 的決策。
   - **R046a tick 2**：12 個 B0 agent-market 各自 tick 2 的決策（R011 e0 3 個 + R045a 9 個）。少於 12 個時拒絕並說明。
   - **R046a 大量重買**：R011 e0 r3、R045a e2 r1、r3 在 tick 2 之後的決策，每個 agent-market 依回合分層抽 20 個（共 60 個）。agent-market 的認定用 events 中 qty > 1 的成功購買，不寫死名單；結果須等於上述 3 個，否則拒絕並回報。
   - **R046b**：R045a 的 9 個 agent × 5 個回合，每格隨機抽 3 個（共 135 個）。格內不足 3 個時取全部，並在輸出中列出。
   - 抽樣 seed 與 context 清單的 hash 寫入 manifest。
3. **條件**
   - 歷史轉換沿用 `transform_history`：S0、P-ignore、P-terse 用 `full`；S1 用 `no_reasoning`。
   - persona 以 `replace_persona` 替換。
   - 種子 `{seed}:{condition}:{tid}:{k}`；取樣數：R046a tick 2 每格 20 次，其餘 3 次。
   - 生成參數同 R044（temp 0.7、top_p 0.95、thinking 關閉、max_tokens 8192），寫入 manifest 的 `generation_params`；`--vllm-cmd` 必填（同 ticket 08）。
4. **CPU 工程前檢**（`--stage precheck`，不需要 GPU）
   - 對每個被選中的 context，以 Qwen3.5-4B 的 tokenizer 和 chat template（含 tools）重建 S0 prompt，計算 token 數，與該事件記錄的 `llm.usage.input_tokens` 比對。
   - 100% 相同才寫入 `precheck.json`（pass）；`--stage main` 在沒有通過的 `precheck.json` 時拒絕執行。
   - tokenizer 檔案不在本機時，明確報錯並提示改在實驗室 CPU 上執行；不得略過。
5. **執行**（`--stage main`）
   - 一個 vLLM session 依序跑 R046a、R046b；`--resume`、`--workers`、`--budget-gpu-h`、`--dry-run` 同 ticket 08。
   - 帳本：里程碑 `M2-diag-c`，開跑前用 `ledger_for` 檢查 `lab_caps.yaml`。
   - `--stage combined`：讀 `analyze` 的判斷結果；通過的規則少於 2 條時拒絕。開跑前估計所需 GPU-h，超過剩餘上限時停下並回報（§14.8），不自動縮減。
6. **計分與分析**（`analyze`，CPU 可單獨重跑）
   - 計分沿用 `score_generation`、`acc_for`、`metrics_of`。
   - 主要：R046a 的 qty > 1 比例差（B0-q1 − B0），tick 2 與大量重買分開；R046b 的 D 差（條件 − S0）。安全檢查：V、W 的差。
   - 配對：每個（條件、context）先平均取樣，再以 context 為單位 bootstrap 2000 次，報 95% percentile CI；所有 cell 共用同一組重抽樣。
   - **§14.6 判斷**由程式依規則輸出（包括「無法判定」：該組 B0 的 qty > 1 生成少於 5 次）；輸出每一項的數值與結果。
   - 描述：R、R_excl_dup、N、8 類錯誤分類、input／output token、stale-copy rate（§14.5 定義；依實際送出的 prompt 計算，S1 恆為 0 並註明）。
   - 輸出 `runs/R046/summary.json`、`summary.md`。`summary.md` 開頭固定寫明「探索性、看過 R045 後提出、判斷只決定是否列為市場候選，不是 persona 有效或無效的結論」，並列出全部比較。
7. **文件**
   - Runbook `docs/research/LAB_3090_RUNBOOK.md` 新增 R046 的步驟：precheck → dry-run → main →（條件式）combined → analyze → 打包帶回。
   - `lab_caps.yaml` 由使用者修改；程式不得寫入。

## Acceptance Criteria
- [x] 三個 persona 檔與 §14.3 逐字相同（測試比對計畫中的文字），hash 已登記。
- [x] 以 R045b 為來源時拒絕（測試）。
- [x] 本機 R011、R045a 上：
  - tick 2 context 12 個；
  - 大量重買的 agent-market 自動認定為 3 個，且等於 R011 e0 r3、R045a e2 r1、r3；
  - R046b 135 個 context，分層數量列在 Comments。
- [x] S1 只清空歷史 assistant 的 `content`；當前 observation 在四個條件中完全相同（沿用 ticket 08 的測試方式）。
- [x] precheck：
  - 構造的不一致案例會判不通過（測試）；
  - main 在沒有通過的 `precheck.json` 時拒絕（測試）。
- [x] 判斷規則測試（假資料）：
  - B0-q1：兩組都通過、一組失敗、一組「無法判定」；
  - P-ignore／P-terse：D 的 CI 跨 0、V 或 W 落在變差方向；
  - 合併版退回「只上一個」時，挑選效果量最大者。
- [x] stale-copy rate 依送出的 prompt 計算：S1 為 0；構造的案例數值正確（測試）。
- [x] `combined` 在通過規則少於 2 條、或估計超過剩餘上限時拒絕（測試）。
- [x] 假模型端到端：precheck → dry-run → main → analyze。
- [x] `--dry-run` 在本機成功，列出各部分的生成數（480、360、1,620）與平均 prompt 字元數。
- [x] 兩套測試（`tests`、`training/tests`）全綠，前景跑完。

## 不做
- 不執行任何 GPU 生成；不碰 `lab_caps.yaml`。
- 不改 B0、P-AB、P-AB′ 的內容；不改 `score_generation`、`analyzer.py`、`metrics.py`、`report.py`。
- 不加 §14 以外的條件（例如 S2、組合 persona 的其他排列、等長填充）。
- 不碰 R045b、holdout、E2、E3。

## Comments

### 實作紀錄（2026-12-12）
- 新增 `adlresearch/replay46.py`（`python -m adlresearch.replay46`：`--stage precheck|main|combined`、`--dry-run`、`analyze`）與 `tests/test_replay46.py`（17 個測試）。不改 `diag.py`、`diag_ctx.py`、`score_generation` 的行為。
- persona：`personas/r046_b0_q1.md`（`sha256:3aedbb40…27d1`）、`r046_p_ignore.md`（`sha256:027e998a…4d23`）、`r046_p_terse.md`（`sha256:f8f72c48…e88f`），已登記於 `experiments/frozen_registry.json`。內容＝B0 原文 + 一個換行 + §14.3 附加文字；測試逐字比對計畫中的文字。
- Runbook 新增 §6。
- 全部測試（`tests` + `training/tests`）前景跑完：407 passed，結束碼 0（約 133 秒）。

### 本機 R011／R045a 驗證
- 自動認定的 qty > 1 agent-market：R011 e0 r3、R045a e2 r1、r3，等於 §14.4。
- 選取：a_tick2 12（R011 3、R045a 9）、a_bulk 60（每個 agent-market 每回合 4 個）、b 135（9 個 agent-market × 5 回合 × 3，沒有不足的格），hash `sha256:65247e88de9d9c47981c46cbaddcc20714f3d637f2d5ad9c0be713e1753127e2`。
- 被選中的 context 全部有記錄的 `input_tokens`，沒有 length retry 或 context retry。
- dry-run：生成數 480／360／1,620（共 2,460）；平均 prompt 字元數 a_tick2 約 17.8k、a_bulk 約 40.1k、b 的 S0 39.0k／S1 33.5k（−14%）／P-ignore 39.3k／P-terse 39.1k；依記錄的 input token 與 R044 的 prefill 速度估計 **2.15 GPU-h（不含啟動）**，加啟動約 2.3 h，在 2.5 h 上限內；R046c（約 0.6 h）幾乎一定超過剩餘上限，屆時工具會停下回報。
- 本機沒有 transformers，precheck 無法在本機執行；需在實驗室 vLLM 的 venv 執行（工具會明確報錯，不會略過）。

### 設計決定與注意事項
- **tid**：`{run}:{market}/{agent}/{tick}`，避免 R011 與 R045a 的 `e0_m0` 撞名。
- **precheck**：用一個不連網的 capture client 讓 `LLMPolicy.decide` 產生與實際完全相同的請求（messages、tools、`chat_template_kwargs`），再以 tokenizer 的 chat template 計數；比對對象是該回合**第一次**呼叫的 input tokens（有 length retry 時取 `length_retries[0]`）。有 context retry 的回合記為不可比較，不可比較也算不通過。tool_calls 的 arguments 在計數前由 JSON 字串轉成 dict（Qwen 的 chat template 需要 dict）；若實驗室上仍有系統性落差，precheck 會判 INVALID，需要回來修。
- **種子**：依 §14.4 字面 `{seed}:{condition}:{tid}:{k}`（不同條件的種子不同；R044b 是依 persona）。
- **配對**：每個（條件、context）的取樣先加總（V、R、W 與 qty > 1 等同平均；D 為加總後的比率，同 R044b），再以 context 為單位 bootstrap，兩個條件共用同一組重抽樣。
- **B0-q1 的效果量**（單一規則退回時使用）：可判定的 context 組的 qty > 1 差的平均。
- **R046c**：persona 由程式依通過的規則串接，寫到 `runs/R046/persona_combined.md`，hash 記入 manifest；`combined` 在通過規則 < 2 條，或「估計時數 + 已用 > 上限」時拒絕。
- 未做 GPU 生成；`runs/R046` 沒有實際結果。


### 實驗室 precheck 第 1 次（2026-12-12）：INVALID，工程錯誤已修
- 185/185 個 context 的 rebuilt 都是 2（recorded 7,6xx–22,6xx）。原因：新版 transformers 的 `apply_chat_template(tokenize=True)` 回傳 BatchEncoding，`len()` 是鍵的數量（`input_ids`、`attention_mask`），不是 token 數。
- 修正：`chat_token_counter` 先以 `tokenize=False` 渲染文字，再用 `tok(text, add_special_tokens=False)` 編碼計數（與 vLLM chat endpoint 的做法相同）；回歸測試 `test_chat_token_counter_counts_tokens_not_keys`。不是研究結果；修好後重跑 precheck。

### 實驗室 precheck 第 2 次（2026-12-12）：INVALID，重建規則錯誤已修
- 171/185 相符；14 筆不符全部是 R045a e1 B0_r3，差值 24、96、120、144（每回合歷史 +24，視窗滿 6 回合後固定）。
- 原因：`diag.load_contexts` 在 state 非空時一律把 `private_state` 放進歷史工具呼叫；`LLMPolicy` 只在模型該次呼叫有寫時才放（值也是原樣、不截斷）。該 agent 只在 tick 1 寫了 state。
- 修正：`diag.written_state` 從記錄的 `raw_arguments`（或文字解析的呼叫）判斷；`load_contexts(state_args="engine")` 只供 R046 使用；預設 `legacy` 不變，R044／R044b 可照原紀錄重現。本機核對：R046 選中的 185 個 context 只有這 14 筆改變。
- R044／R044b：100 個抽樣回合中 3 個（TA 來源）當時的重播 prompt 與市場不同；記在計畫 §14.8，不改判定。
- 測試：`test_written_state_reads_the_raw_call`、`test_engine_rule_drops_state_the_model_did_not_write`；全部測試結束碼 0。

### 結果（2026-12-12）
- main 跑完 2,460 生成，infra 0，2.746 GPU-h。第一次在 2.507 觸及 2.5 停下；使用者把 `M2-diag-c` 調為 2.8，並以 `--budget-gpu-h 2.8` 補完（工具有兩道上限：lab cap 與 `--budget-gpu-h`，停止訊息已改為提示後者）。
- 分支 none：q1、ignore、terse 都不列為市場候選。事實、可能解釋與未回答問題見計畫 §14.11。
