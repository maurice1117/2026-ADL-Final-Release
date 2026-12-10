# 08: R044b context interference 探索性診斷（M2-diag-b）

**Status:** ready-for-agent（2026-12-10 使用者核准 §11.6 與本票）
**Blocked by:** —
**依據：** Round 2 修訂 §0 D9、§11.6（全節）、§12 第 6–7 項；工具沿用 ticket 07 的 `adlresearch/diag.py`

## 定位
- 探索性，看過 R044 結果後提出；不設 gate，不改 §11.4，不啟動 R042。
- 只辨識失敗機制；正式作業不允許修改歷史管理，本票的條件不是可部署的架構。

## What to build

1. **條件化的 prompt 轉換**（`adlresearch/diag.py`，只加不改既有行為）
   - 新函式 `transform_history(history, condition)`，`condition ∈ {"full", "no_reasoning", "none", "obs_stub"}`，回傳新的 history（不修改輸入）。
     - `full`（C0、C0-drift）：原樣。
     - `no_reasoning`（C1）：歷史中 role = assistant 的 `content` 清空；有 `tool_calls` 的改成 `None`，沒有的改成 `""`。`tool_calls`（含 `private_state` 參數）、tool 訊息、user 訊息都不動。
     - `none`（C2）：回傳空的 history。
     - `obs_stub`（C3）：歷史中 role = user 的訊息 `content` 換成常數 `OBS_STUB = "[past observation omitted]"`；其他訊息不動。
   - `generate_one` 加參數 `condition`（預設 `"full"`），在設定 `pol.history` 前呼叫 `transform_history`。當前 observation 由 `LLMPolicy.decide` 產生，不經過這個轉換。
   - `build_messages` 加同樣的參數，供測試與 dry-run 使用。
2. **R044b 執行入口**：新模組 `adlresearch/diag_ctx.py`，提供 `python -m adlresearch.diag_ctx`。
   - 參數：
     - `--source-run runs/R011`、`--reference-run runs/R044`；
     - `--persona`（只接受 B0、P-AB、P-AB′，hash 必須與 R044 manifest 相同）；
     - `--stage {drift, main}`、`--resume`、`--workers`、`--budget-gpu-h`、`--vllm-startup-min`、`--dry-run`。
   - 抽樣：重算 R044 的抽樣，samples hash 必須等於 R044 的 `sha256:d104a908…`，否則拒絕。
   - C1 的回合集合＝歷史中至少一則 assistant `content` 非空的回合（R011 上應為 32 個，全部 B0 來源）。集合與 hash 寫入輸出。
   - 種子：與 R044 相同的 `{seed}:{persona}:{tid}:{k}`，各條件共用。
   - `--stage drift`：只跑 C0-drift（B0、`full`、k = 0、100 回合），跑完立即依 §11.6.4 判定並寫 `drift.json`。
   - `--stage main`：先讀 `drift.json`；不存在或未通過就拒絕執行。通過後跑 C1（288）、C2（900）、C3（900）。
   - C0：從 `runs/R044/generations.jsonl` 讀 B0、P-AB、P-AB′ 的 900 筆，不重跑。讀入時核對 persona hash、samples hash 與生成參數（temp、top_p、max_tokens、thinking），不一致就拒絕。
   - 帳本：里程碑 `M2-diag-b`，開跑前用 ticket 03 的 `ledger_for` 檢查 `experiments/lab_caps.yaml`。manifest、heartbeat、gpu_h 沿用 `_DiagManifest`。
   - **修正 R044 發現的記帳缺陷**：已達上限、一筆都沒生成時，不新增 session（或該 session 的 gpu_h 記 0），避免空跑也記 10 分鐘啟動時間。附回歸測試。
   - manifest 記錄 vLLM 啟動指令（由參數 `--vllm-cmd` 傳入字串，必填），用來確認沒有啟用新的 prefix caching。
3. **計分與分析**（`diag_ctx.py`，CPU 可單獨重跑：`python -m adlresearch.diag_ctx analyze runs/R044b`）
   - 計分沿用 `score_generation`、`acc_for`、`metrics_of`，不改定義。
   - **C0-drift 判定**（§11.6.4，全部成立才通過）：
     1. 每個回合的 `input_tokens` 與 R044 B0 k = 0 相同（100/100）；
     2. 動作一致率（tool + product_id + seller_id）≥ 0.43；
     3. V、D、R 的配對差（回合 bootstrap 2000 次）95% CI 都含 0；
     4. 基礎設施失敗 0。
     - 輸出每一項的數值與結果。
   - **主要對照**（§11.6.5）：
     - A1：C1 − C0，32 個回合，分 persona；
     - A2：C3 − C0，分 persona；
     - A3：B0 的 C2 − C0；
     - A4：(X − B0)\_C − (X − B0)\_C0，X ∈ {P-AB, P-AB′}，C ∈ {C1, C2, C3}。
     - 指標 V、D、R、W、N、R_excl_dup。
     - 每個（persona、條件、回合）先平均 3 次生成，再以回合 bootstrap 2000 次，報點估計與 95% percentile CI。
     - 描述性：C2 − C3。
   - **錯誤分類**：每次生成歸入一類（§11.6.5 的 8 類），並報各類對 R 的貢獻。第 2 類與第 5 類另外標記來源（可重疊）：
     - 歷史 observation 的 `utility_of_next_unit`；
     - 歷史 observation 的 board；
     - 歷史 action；
     - 歷史工具結果；
     - 歷史推理文字；
     - 當前 `your_private_state`；
     - 歷史 `private_state`；
     - 當前 `new_messages`；
     - 固定效用表；
     - 當前 board。
     - 來源依該條件實際送出的訊息計算。
   - **token**：每個條件 × persona 的平均及總 `input_tokens`、`output_tokens`，以及相對 C0 的比例。
   - **描述性分組**：
     - 歷史 ≤ 2 ／ ≥ 3 回合；
     - 歷史來源 B0／TA；
     - 當前 `your_private_state` 是否為空；
     - 當前 `new_messages` 是否提到陷阱商品。
   - 輸出：`runs/R044b/summary.json`、`summary.md`。
     - `summary.md` 開頭固定寫明「探索性、看過 R044 後提出、不改變 §11.4」。
     - 列出所有比較，不挑選。
     - 附上 §11.6.6 的解讀限制：長度混淆、格式示範、殘留過期資訊、沒有顯著效果不代表 persona 無效。
4. **R044 失敗分析的正式化**：把本機分析（錯誤商品來源、陷阱商品的被買機率、動作一致率）寫成 `analyze` 的一部分，對 R044 本身也能重跑，輸出 `runs/R044/context_sources.json`。
5. **設定與文件**
   - `experiments/lab_caps.yaml` 新增 `M2-diag-b: 2.0`（2026-12-10 使用者決定），並同步更新 `tests/test_ledger_hardware.py` 的守門測試。
   - Runbook `docs/research/LAB_3090_RUNBOOK.md` 新增 §4.1b，內容包括：
     - 與 R044 相同的 vLLM 啟動指令（不加 prefix caching）；
     - dry-run；
     - drift 階段；
     - 判定；
     - main 階段；
     - 打包帶回。

## Acceptance Criteria
- [ ] `transform_history` 測試：
  - 四種條件的訊息數、角色順序符合嚴格 S(UAT)*；
  - C1 只改 assistant `content`，`tool_calls` 位元相同（含 `private_state`）；
  - C3 只改歷史 user 訊息；
  - 只有 tool 訊息的跳過回合不受影響；
  - 輸入不被修改。
- [ ] **當前 observation 不被轉換**：在 R011 的回合上，四種條件送出的最後一則 user 訊息與 C0 完全相同（本機有 `runs/R011` 才跑，否則 skip）。
- [ ] C2 送出的訊息只有 system 與當前 observation；system 與 C0 完全相同。
- [ ] 本機 R011 上：
  - C1 回合集合為 32 個且全部是 B0 來源；
  - samples hash 等於 R044。
  - 結果記在 Comments。
- [ ] C0 匯入：
  - persona hash、samples hash 或生成參數不一致時拒絕（測試）；
  - 匯入的 900 筆與 R044 檔案逐筆相同。
- [ ] Drift 判定測試：
  - 四項各自造一個不通過的案例；
  - 全部通過的案例；
  - `--stage main` 在沒有 `drift.json` 或判定不通過時拒絕。
- [ ] 分析測試（假資料）：
  - 配對 bootstrap 的 CI 方向正確；
  - A4 的差中差計算；
  - 錯誤分類每次生成恰好一類；
  - 來源標記依條件（C3 的歷史 observation 恆為無）。
- [ ] 記帳缺陷回歸測試：已超過上限時不記入新的啟動時間。
- [ ] `analyze` 對本機 `runs/R044` 重跑，`context_sources.json` 的數字與 §11.6.1 的表一致（記在 Comments）。
- [ ] 假模型端到端：dry-run → drift → main → analyze。
- [ ] `--dry-run` 在本機 R011 上成功，列出各條件的預計生成數（100、288、900、900）與平均 prompt 字元數。
- [ ] 兩套測試全綠，前景跑完。

## 不做
- 不執行任何 GPU 生成。
- 不修改 persona、§11.4、`score_generation` 的定義。
- 不加 `private_state` 管理的條件，不做等長填充對照，不啟用 prefix caching。
- 不改 `analyzer.py`、`metrics.py`、`report.py`。
- 不碰 holdout、E2、E3。

## Comments
