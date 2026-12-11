# 09: R045（= R042-E）探索性市場驗證：matched market 工具

**Status:** resolved（2026-12-11 實作完成；使用者核准計畫 §13，`M4-explore` 上限 8.5 GPU-h）
**Blocked by:** —
**依據：** Round 2 修訂 §0 D10（待核准）、§13（全節）

## 定位
- 探索性，看過 R044、R044b 後提出；不是 R042、不選 v1、不改 §11.4、不解除 R042 的啟動條件。
- 不改市場規則、歷史管理、persona 內容、模型權重；不碰 `adlmarket/`、`configs/`。

## What was built
1. `adlresearch/config.py`：`Variant.seat_name`（選填）。matched run 用同一組席位 ID；`config_hash` 在未設定時排除這個欄位，舊 config 的 hash 不變（R011：`sha256:2ddef802…dbcd`，有測試）。重複的席位名稱會被拒絕。
2. `adlresearch/materialize.py`：owner = `seat_name or name`（一行）。
3. `experiments/R045a_explore_B0.yaml`、`R045b_explore_PAB.yaml`、`R045c_explore_PABp.yaml`：只差 run_id、hypothesis、label、persona；persona、LoRA、item list 都 pin sha256。
4. `experiments/R045_set.yaml`：matched set 定義（baseline、repeats 3、allowed item list = E1、reference = R011 e0）。
5. `adlresearch/explore.py`（`python -m adlresearch.explore validate|analyze`）
   - `validate`：config 規則（只允許上述欄位不同、persona 不重複、E1 only、非 holdout、pin hash）＋三個 run 的引擎 `--mock-llm --dry-run` 席位計畫逐席比較＋R045a e0 與 R011 比較。
   - `analyze`：讀各 run 的 manifest（completed、config hash 與現行 config 相同）、席位計畫、persona 驗證（system prompt 的 persona 段落與檔案逐字相同）、歷史一致性；每個 focal 決策用 `diag.score_generation`／`acc_for`（§11.3）與 `diag_ctx.classify`（§11.6.5）計分；analyzer 的 surplus 與 §4.2 機制指標；市場、逐 configuration 差、雜訊下限、逐回合、成本、擴大樣本估算。輸出 `turns.csv`、`agent_markets.csv`、`markets.csv`、`rounds.csv`、`summary.json`、`summary.md`。
6. `tests/test_explore.py`（22 項，CPU）。
7. 文件：計畫 §13、tracker R045a/b/c、runbook §5。

## Acceptance（CPU，已執行）
- [x] `explore validate`：三個 run 的席位計畫逐席相同（e0_m0、e1_m0、e2_m0 三者彼此不同）；R045a e0 與 R011 逐席相同。
- [x] Smoke：三個 `--mock-llm` run（各 3 市場）→ `analyze --allow-mock`。mock agent 不讀 persona，所以三個 run 的所有指標逐 configuration 差都是 0（證明 persona 以外的條件完全匹配）；三個 configuration 彼此不同。
- [x] Logging：每個 focal agent-market 30 個 turn 都有 observation、action、result、cash、oracle、分類；`events.jsonl`、`agents.jsonl`、`transcript.jsonl`、`scores.json`、`final.json` 都在。
- [x] 指標正確性：在 R011（實驗室實際 run）上，explore 的逐回合 V、D、W、R、best_net、history_turns_shown 與 `diag.load_contexts` + `score_generation` 逐筆相同；surplus −24.53／80.29／−146.58 與 wasted cash 93.35／23.00／212.43 與 tracker 相同。
- [x] Persona 驗證：R011 的 3 個 system prompt 與 B0 persona 相同；換成 P-AB 文字時 3 個都被判不符。
- [x] 重現性：同一資料重跑 analyze，輸出 hash 與 `turns.csv` 位元組相同。
- [x] 安全重跑：未完成（mock 未加旗標）、缺 run、config 在 run 後被改動，都會被拒絕；`--allow-partial` 可分段看。
- [x] 全部測試：378 passed，1 skipped（既有的 torch skip）。

## Comments
- 未執行任何 GPU 工作。`lab_caps.yaml` 的 `M4-explore: 8.5` 依使用者 2026-12-11 的指示寫入。
- `parallel_markets` 不使用（未經 pilot 驗證）。

## Amendment 2026-12-11：go/no-go（計畫 D11、§13.7a）
- 使用者決定先用 1 個市場判斷是否值得花完整的 6–7 GPU-h：R045b（P-AB）的 e0 vs R011 的 B0 e0。
- `materialize --stop-after-markets N`：引擎輸出完成 N 個市場（`scores.json`）就停下引擎，manifest 狀態 `interrupted`、session 記 `stopped_after_markets`；`--resume` 接續。N < 1 在寫 manifest 前就拒絕。
- `explore gate SET --run R045b --out DIR`：從暫停 run 的引擎輸出（或已完成的 run）只取已完成的 e0 市場，與 reference（R011）e0 比較，輸出 `gate.md`／`gate.json`。判定 INVALID／GO／NO-GO，門檻沿用 §4.2（M_dup −$20、M_miss −0.15）與 §4.5（no_call ≤ 20%）。
- 測試：`tests/test_materialize.py`（暫停後 resume 跑完 3 個市場、GPU-h 累加；N=0 拒絕且不寫 manifest）；`tests/test_explore.py`（行為相同 → NO-GO 且檢查全過；從暫停 run 的引擎輸出只讀 e0、e0 未完成時拒絕；門檻邊界 5 組；工程檢查失敗 → INVALID；R011 reference 側數值與 analyze 路徑一致）。
