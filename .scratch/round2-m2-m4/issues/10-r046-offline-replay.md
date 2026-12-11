# 10: R046 Mechanism-driven 離線重播（M2-diag-c）

**Status:** ready-for-agent（計畫 §14 已登記並 commit `d762900`；尚未實作）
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
- [ ] 三個 persona 檔與 §14.3 逐字相同（測試比對計畫中的文字），hash 已登記。
- [ ] 以 R045b 為來源時拒絕（測試）。
- [ ] 本機 R011、R045a 上：
  - tick 2 context 12 個；
  - 大量重買的 agent-market 自動認定為 3 個，且等於 R011 e0 r3、R045a e2 r1、r3；
  - R046b 135 個 context，分層數量列在 Comments。
- [ ] S1 只清空歷史 assistant 的 `content`；當前 observation 在四個條件中完全相同（沿用 ticket 08 的測試方式）。
- [ ] precheck：
  - 構造的不一致案例會判不通過（測試）；
  - main 在沒有通過的 `precheck.json` 時拒絕（測試）。
- [ ] 判斷規則測試（假資料）：
  - B0-q1：兩組都通過、一組失敗、一組「無法判定」；
  - P-ignore／P-terse：D 的 CI 跨 0、V 或 W 落在變差方向；
  - 合併版退回「只上一個」時，挑選效果量最大者。
- [ ] stale-copy rate 依送出的 prompt 計算：S1 為 0；構造的案例數值正確（測試）。
- [ ] `combined` 在通過規則少於 2 條、或估計超過剩餘上限時拒絕（測試）。
- [ ] 假模型端到端：precheck → dry-run → main → analyze。
- [ ] `--dry-run` 在本機成功，列出各部分的生成數（480、360、1,620）與平均 prompt 字元數。
- [ ] 兩套測試（`tests`、`training/tests`）全綠，前景跑完。

## 不做
- 不執行任何 GPU 生成；不碰 `lab_caps.yaml`。
- 不改 B0、P-AB、P-AB′ 的內容；不改 `score_generation`、`analyzer.py`、`metrics.py`、`report.py`。
- 不加 §14 以外的條件（例如 S2、組合 persona 的其他排列、等長填充）。
- 不碰 R045b、holdout、E2、E3。

## Comments
