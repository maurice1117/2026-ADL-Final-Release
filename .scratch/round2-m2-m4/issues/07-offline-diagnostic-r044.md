# 07: 離線單步診斷工具（R044，M2-diag）

**Status:** resolved
**Blocked by:** —（persona 定稿不阻擋本票；測試用替代 persona）
**依據：** Round 2 修訂 §0 D8、§11（全節）、§5

## What to build
新模組 `adlresearch/diag.py`（加上 `python -m adlresearch.diag` CLI）和測試。

1. **抽樣**
   - 讀一個 R011 類型的 run 目錄（`markets/*/events.jsonl`、`agents.jsonl`），只取 buyer 的 `turn`。
   - 用固定 seed 分層抽樣：80 個「至少有一個期望淨賺 > 0 的候選」的回合 + 20 個「沒有」的回合。
   - B0 與 TA 的回合都可抽。
   - 抽樣結果寫成 JSONL 並記錄 hash，讓每個 persona 用同一批回合。
2. **Prompt 重建**
   - 取 `agents.jsonl` 該 agent 的 `system_prompt`，只替換 `<<<PERSONA_SECTION>>>` 與 `<<<END_PERSONA_SECTION>>>` 之間的文字。
   - 用與引擎相同的方式重建對話：`adlmarket/prompts.py` 的 `observation_message`，history 視窗取 prompt 中宣告的回合數（R011 為 6）。先讀 `adlmarket/engine.py` 確認訊息構成。
   - 無法精確重建的部分，寫進輸出的 `deviations` 欄位，並記在 Comments。
   - tools 用 `adlmarket/tools.py` 的 `build_tools("buyer", ...)`，與市場一致。
3. **生成**
   - 透過 `adlmarket/client.py` 的 `ModelClient`，打到 OpenAI 相容的 vLLM endpoint。
   - 設定與市場相同：temp 0.7、top_p 0.95、thinking off，max_tokens 與引擎一致。
   - 每個（回合 × persona）取樣 3 次。
   - persona 以檔案路徑傳入，可多個，每個附名稱。
   - 正式執行前用 `adlresearch/registry.py` 的 `check_launch` 檢查 persona hash，與 ticket 04 的流程相同。
4. **計分**（§11.3）
   - 每次生成：解析 tool call，算 V、D、R、W、N。
   - EV：`quality_varies` 商品 EV = 效用 × (0.31 + 0.69 × 0.4)，其他 EV = `utility_of_next_unit`。常數集中定義並註明 §11.3。
   - Oracle 考慮 `board` 與 `offers_to_you`，只取有庫存、可負擔的候選。
   - 每個 persona 輸出彙總與以回合為單位的 bootstrap 95% CI。
   - 依 §11.4 輸出：
     - 每個候選與 B0 的 R 差及 CI；
     - gate 判定（V ≥ 0.80、D < B0、R < B0 且 CI 不含 0）；
     - P-AB／P-AB′ 的選定規則結果（R 差 < $1 取 P-AB′）；
     - 分離檢查的描述數字（P-A、P-B 的 D、R；P-B 另報排除重複購買後的 R）。
   - 規則照 §11.4 逐字實作，不自行加條件。
5. **輸出與帳本**
   - 寫 `runs/R044/`：manifest（`adlresearch.manifest`，milestone `M2-diag`，含 heartbeat 與 gpu_h）、逐次生成的 JSONL、`summary.json`、`summary.md`。
   - 開跑前用 ticket 03 的 `ledger_for` 檢查 `experiments/lab_caps.yaml` 的 M2-diag 上限（1.0 h）。
   - `--dry-run` 只做抽樣與 prompt 重建，不呼叫模型。
6. **Runbook**：在 `docs/research/LAB_3090_RUNBOOK.md` 新增 R044 章節，放在 R042 之前，內容包括：
   - 啟動 vLLM；
   - persona 登記；
   - dry-run 與正式執行；
   - 用 sync pack 帶回結果。

## Acceptance Criteria
- [x] 假模型（不需 GPU）的端到端測試：抽樣 → 重建 → 生成 → 計分 → 輸出。
- [x] 計分測試涵蓋：
  - 無效呼叫；
  - 買不在表上的商品；
  - qty > 1；
  - `quality_varies` 的 EV；
  - 沒有正候選時 wait 的 R = 0；
  - `accept_offer`。
- [x] §11.4 決策規則測試：
  - 兩版都過 gate；
  - R 差恰為 $1；
  - 只有一版過 gate；
  - 都不過。
- [x] Prompt 重建測試：在 R011 的一個回合上，替換 persona 後其餘文字與原 `system_prompt` 完全相同。這項用本機的 `runs/R011` 驗證；不存在時 skip。
- [x] 在本機 `runs/R011` 上執行 `--dry-run` 成功，抽樣數 100（80 + 20）；結果記在 Comments。
- [x] persona 未登記或 hash 不符時拒絕執行（測試）。
- [x] 兩套測試全綠。

## 不做
- 不執行任何 GPU 生成。
- 不寫、不 commit 真正的 persona（`personas/` 由使用者撰寫）。
- 不改 `analyzer.py`、`metrics.py`、`report.py`（ticket 06）。
- 不碰 holdout、E2、E3。

## Comments

### 完成紀錄（2026-12-10）
**交付：** `adlresearch/diag.py`（`python -m adlresearch.diag`）、`tests/test_diag.py`（40 個測試）、`tests/fixtures/diag/`（`make_fixture.py` + 小型合成 run）、`docs/research/LAB_3090_RUNBOOK.md` §4.1a（在 R042 之前）。

**驗收證據**
- 端到端（假模型）：`test_end_to_end_with_fake_model` 抽樣 → 重建 → 生成 → 計分 → manifest／generations／samples／summary.json／summary.md；另有 resume、連續 infra 失敗中止、dry-run 不呼叫模型也不寫 manifest。
- 計分：無效呼叫、買不在表上的商品、qty > 1、`quality_varies` EV（0.586）、沒有正候選時 wait 的 R = 0、`accept_offer`（含不存在的 offer）、庫存 0 的購買（標記 infeasible，仍照 §11.3 字面計 EV − 價格）。
- §11.4：兩版都過 gate（R 差 ≥ $1 取較低者；< $1 取 P-AB′）、R 差恰為 $1 不算 < $1、只有一版過、都不過；V = 0.80 邊界含等號。
- Prompt 重建：`test_r011_persona_swap_leaves_rest_of_system_prompt_identical`（本機有 `runs/R011` 才跑，否則 skip）：替換 persona 後其餘文字與原 `system_prompt` 完全相同；並且 298 個 buyer 回合的重建訊息數全部等於原紀錄的 `prompt_messages`。
- persona 未登記、登記後被改（hash 不符）→ `FrozenArtifactMismatch`（dry-run 也拒絕，且不呼叫模型）；3090 上限：宣告 1.5 h > 1.0 h 或 `lab_caps.yaml` 沒有 M2-diag → `BudgetExceeded`。
- 全套：`.venv-cpu/Scripts/python.exe -m pytest`（`tests` + `training/tests`）317 passed、1 skipped（沒有 torch），前景跑完。

**R011 dry-run 結果**（`python -m adlresearch.diag --source-run runs/R011 --dry-run --persona B0=agents/example_student/buyer/persona_1.md`）
- 取樣 **100 個回合**（B0 35、TA 65），seed 0，samples hash `sha256:d104a908076283c6388c524f498edaa5e4e1eba4c519d6cbfebf9bb9e02e5239`。
- **但分層是 89 + 11，不是 80 + 20**：R011 共 300 個 buyer 回合，其中 2 個是引擎強制 wait（輸出 token 預算用完，沒有呼叫模型），其餘 298 個裡只有 **11** 個沒有期望淨賺 > 0 的候選，湊不到 20。工具取全部 11 個，正例補到 89，總數維持 100（需要使用者知道；若要嚴格 80 + 20，只能換資料來源）。
- 重建訊息數與原紀錄 `prompt_messages` 相符：抽樣的 100/100、全部 298/298。5 個 persona × 3 次取樣 = 1,500 次生成（dry-run 只放 B0，計畫 300）。

**Prompt 重建的偏差**（也寫在輸出的 `deviations` 欄位）
1. 事件紀錄沒有保存「模型有沒有傳 `private_state`」；重播的 assistant 呼叫在該回合之後的狀態非空時就帶上 `private_state`（近似）。
2. history 的 assistant 呼叫用引擎修復後的 args，不是模型原始的 argument 字串。
3. `history_board` 假設為預設 `full`（R011 的 config.yaml 不在本機）。
4. buyer tools 用 `build_tools('buyer')` + R011 的 phase 2 頻道設定重建（board、dm、buyer_room、reviews；無 swaps、無 certification）；R011 沒存 tool schemas。
5. 歷史行動是原 agent（B0／TA）的，不是候選 persona 的（計畫 §11.3 已列限制）。
6. 輸出 token 預算低於 64 的回合不抽（引擎在那裡不會呼叫模型）。
7. B0 用 base 模型服務（R011 的 identity LoRA = base 權重）。
8. 同一回合每個 persona 取樣用不同 seed（引擎市場統一用 seed 0；相同 prompt 同 seed 會得到相同的 3 次樣本）。

**§11.3 沒寫清楚、我選的定義**（全在 `diag.py` 的 docstring / 常數處）
- V：所有生成為分母；購買必須指到 board 上存在的 listing（seller + product）或 `offers_to_you` 裡的 offer。庫存／現金不足仍算 V 有效（購買「存在」），另在每筆生成標 `feasible`，summary 報告 `infeasible_purchases` 數量，R 不另外處罰。
- D：分母 = 購買呼叫（`buy_listed`／`accept_offer`）；分子 = 商品不在 `utility_of_next_unit`、或 qty > 1、或 `accept_offer` 指到不存在的 offer。
- R：qty > 1 時淨賺 = EV（只有一單位效用）− 單價 × qty；offer 價格當單價（`Market._trade(price, qty)`）。
- W：分母 = oracle 最佳淨賺 ≥ $10 回合上的生成；分子 = 其中沒有購買的。N：分母 = 有效購買；分子 = 淨賺 < 0。
- bootstrap：以回合為單位重抽 2,000 次，所有 persona 共用同一組重抽 → R 差是成對的；CI 取 2.5／97.5 百分位。「CI 不含 0」且 R 差 < 0 才算通過。
- 分離檢查另報每個 persona 的 `R_excl_dup`（排除「買不在表上商品」的購買後的 R），`pattern_observed` 僅為描述。
- manifest 的 `gpu_h` = 生成時間 +（預設 10 分鐘的 vLLM 啟動時間，`--vllm-startup-min`）；超過宣告的 1.0 h 就不再發新請求。`sync pack` 的白名單只含 manifest.json、summary.json；其餘檔案用 Runbook 的第二個 tar 帶回。

**實驗室指令**（Runbook §4.1a 有完整流程：登記 → dry-run → 啟 vLLM → 執行 → 帶回）
```bash
python -m adlresearch.diag --source-run runs/R011   --persona B0=agents/example_student/buyer/persona_1.md   --persona P-AB=personas/diag_p_ab.md --persona "P-AB'=personas/diag_p_ab_prime.md"   --persona P-A=personas/diag_p_a.md --persona P-B=personas/diag_p_b.md
# 先加 --dry-run 檢查；vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 #   --max-model-len 64000 --enable-auto-tool-choice --tool-call-parser qwen3_coder --language-model-only #   --reasoning-parser qwen3 --max-num-seqs 64
```
候選 persona 檔名只是建議；三個 `personas/` 檔案必須先用 `adlresearch.registry register ... --kind persona` 登記。
