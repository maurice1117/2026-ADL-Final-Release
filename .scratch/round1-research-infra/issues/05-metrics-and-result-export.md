# 05: 指標計算與結果匯出

**Status:** resolved
**Blocked by:** 04
**平行：** Wave D，可與 11 同時進行
**Spec：** Metrics & Result Export（stories 63–69）；`refine-logs/EXPERIMENT_PLAN.md` §3.5–§3.6、§8

## Objective
把 analyzer 的 agent-market 表轉成 Round 1 的決策數字：錨點分數、相對 TA 差、成對差與 CI，套用事前登記的判定規則，並以固定 schema 匯出，可直接更新 tracker 與 Research Wiki。

## Scope
**包含**
- 錨點分數：官方公式（每 economy 將 TA 原始分數排序，位置 `floor(p/100 × (n−1))`，P10 → 0.15、P80 → 0.85，不設上限），每 economy 一次再平均；同一 variant 的 replica 平均為主指標。
- 相對 TA 差：agent 原始分數 − 同市場 TA 平均。
- Best-of-replicas 分數（標示為向上偏誤的參考值）。
- 成對比較：B1−B0、B2−B0、B3−B2、交互作用 (B3−B2)−(B1−B0)；以 (economy, market) 為重抽單位的 block bootstrap 95% CI，固定 seed。
- 判定規則：|Δ| ≥ 0.10 且 CI 不含 0 → 「有效果」（附方向）；否則「無法區分」。
- 每 agent-market 標準差與「偵測 0.10 需要幾個 economy」估計（M1 → M2 gate）。
- 匯出：固定 schema 的 CSV／JSON、markdown 摘要；摘要分三段：已驗證的事實、可能的解釋、尚未回答的問題（AGENTS.md #7），並附可貼入 tracker 的列。

**不包含**：自動寫入 Research Wiki（只產生可貼入的內容）；繪圖以外的報告排版。

**檔案歸屬（獨占）**：研究套件的 metrics／export 模組與其測試。

## Acceptance Criteria
- [x] 錨點分數與 `adlmarket/report.py` 在同一 mock run 上算出的官方 grade 一致（容許浮點誤差）。
- [x] 手算的小型案例（3 個 TA、已知分數）結果正確，含分數高於錨點上限時不截斷。
- [x] 固定 seed 時 bootstrap CI 可重現。
- [x] 判定規則在邊界案例（Δ = 0.10、CI 剛好碰到 0）行為符合定義。
- [x] 匯出檔 schema 固定並有文件說明；markdown 摘要包含三段。

## 所需讀取的文件
- `adlmarket/report.py`（約 200–300 行：錨點與取最佳 persona）、`adlmarket/setups.py`
- `docs/research/PROBLEM_ANALYSIS.md` §1.2
- `refine-logs/EXPERIMENT_PLAN.md` §2（RQ 與判定）、§3.5–§3.6、§8.3
- Ticket 04 的 agent-market 表 schema

## 測試及驗證方式
- pytest：與官方 report 對照的整合測試（mock fixture）、手算案例、bootstrap 決定性、判定規則邊界。

## Comments

### 實作摘要（05 完成）
**位置**：`adlresearch/metrics.py`；測試 `tests/test_metrics.py`（13 項）。只用標準函式庫；未改 `__init__.py`、pyproject、analyzer、fixture、TA 引擎。

### 公開介面
- `metrics_from_runs(run_dirs, seed=20260101, boot=2000) -> MetricsBundle`（內部呼叫 `analyzer.analyze`）；`compute_metrics(rows, ...)` 直接吃 agent-market 列（需 run_id、repeat、market_id、role、variant、owner、agent_id、raw_score）。
- `MetricsBundle`：`.rows`、`.anchors`、`.variants`、`.paired`、`.results()`、`.markdown()`、`.write(out_dir)`。
- 純函式：`compute_anchors`、`grade`、`anchor_position`、`bootstrap_ci`、`decide(delta, ci_low, ci_high)`、`required_economies(sd)`。
- CLI：`python -m adlresearch.metrics RUN_DIR [RUN_DIR...] --out DIR [--seed N] [--boot N]`。

### 定義（與官方一致處／我的選擇）
- 錨點與 grade 同 `adlmarket.report`（TA 複本 `_2` 併回原 TA、`floor(p/100*(n-1)+1e-9)`、不設上限、anchors 相同則 missing）。Economy＝(run_id, repeat)；block＝(economy, market)。
- 主指標＝replica 平均（replica 內先對 economy 平均再平均）；best-of-replicas 恆標 `best_of_replicas_biased=true`。
- 成對差：只用同時含兩邊 variant 的 block，Δ＝block 差的平均；CI＝對 block 重抽的 percentile bootstrap，種子字串 `seed:role:comparison`，決定性。錨點在 bootstrap 中固定。交互作用只用四個 variant 皆有的 block。
- 判定：**|Δ| ≥ 0.10** 且閉區間 CI 不含 0 → `effect`（附方向；2026-12-07 使用者已確認採絕對值，plan／spec 已同步）。恰好 0.10 算有效果；CI 端點等於 0 算含 0。
- 所需 economy 數：`ceil((1.96+0.84)^2·σ²/0.10²)`；≥2 個 economy 用 economy 間 SD，否則 σ_block/√blocks（偏樂觀，`sd_basis` 標明）；>3 則 `gate=report_to_user`。

### 匯出 schema（version 1；完整欄位見輸出的 `SCHEMA.md` 與模組常數）
`agent_market_scores.csv`、`anchors.csv/json`、`variant_summary.csv/json`、`paired_comparisons.csv/json`、`results.json`、`SCHEMA.md`、`result_summary.md`（已驗證的事實／可能的解釋／尚未回答的問題＋tracker 列）。缺值：CSV `missing`、JSON null，浮點四捨五入 6 位。欄位常數：`ROW_COLUMNS`、`ANCHOR_COLUMNS`、`VARIANT_COLUMNS`、`PAIRED_COLUMNS`。

### 測試指令
```
python -m pytest tests/test_metrics.py   # 13 passed
python -m pytest                          # 全綠
python -m adlresearch.metrics tests/fixtures/mock_run_p1 --out <dir>
```
與官方對照：mock run 的 grade 與 `standings.json`、以及直接呼叫 `adlmarket.report.standings` 的結果一致。

### 未解問題
1. mock run 只有 1 個 economy、各 variant 1 replica，bootstrap／所需 economy 數僅由合成表測過，真實數值待 M1。
2. 「可能的解釋」段只輸出 8.3 規則式假說，且僅在判定為 effect 時才出現；內容需人工審閱。
3. bootstrap 未重算錨點（錨點視為固定）；錨點只有 3 位 TA 的不確定性未納入 CI。
4. 同 replica 多 persona 時主指標取平均（官方取最佳 persona）；Round 1 每組 1 persona，無影響。
5. 未跑 code-review skill、未 commit（依指示）。
