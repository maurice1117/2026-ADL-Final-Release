# 07: 離線單步診斷工具（R044，M2-diag）

**Status:** ready-for-agent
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
- [ ] 假模型（不需 GPU）的端到端測試：抽樣 → 重建 → 生成 → 計分 → 輸出。
- [ ] 計分測試涵蓋：
  - 無效呼叫；
  - 買不在表上的商品；
  - qty > 1；
  - `quality_varies` 的 EV；
  - 沒有正候選時 wait 的 R = 0；
  - `accept_offer`。
- [ ] §11.4 決策規則測試：
  - 兩版都過 gate；
  - R 差恰為 $1；
  - 只有一版過 gate；
  - 都不過。
- [ ] Prompt 重建測試：在 R011 的一個回合上，替換 persona 後其餘文字與原 `system_prompt` 完全相同。這項用本機的 `runs/R011` 驗證；不存在時 skip。
- [ ] 在本機 `runs/R011` 上執行 `--dry-run` 成功，抽樣數 100（80 + 20）；結果記在 Comments。
- [ ] persona 未登記或 hash 不符時拒絕執行（測試）。
- [ ] 兩套測試全綠。

## 不做
- 不執行任何 GPU 生成。
- 不寫、不 commit 真正的 persona（`personas/` 由使用者撰寫）。
- 不改 `analyzer.py`、`metrics.py`、`report.py`（ticket 06）。
- 不碰 holdout、E2、E3。

## Comments
