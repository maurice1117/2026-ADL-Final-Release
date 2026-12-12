# 01: R080 Oracle Audit（CPU）

**Status:** resolved（2026-12-12，G-A = CONTINUE）
**Blocked by:** —
**依據：** `refine-logs/EXPERIMENT_PLAN_LORA_L1.md` §4（研究內容以計畫為準；不一致時以計畫為準並回報）

## What to build
- 新模組 `adlresearch/l1audit.py`（只加不改既有行為），CLI：`python -m adlresearch.l1audit --runs runs/R011 runs/R045a --out runs/R080`。
- 讀 events／agents／scores；context 用 `diag.load_contexts(state_args="engine")`；以 evaluation oracle（`diag.score_generation`）計算實際動作的 V、D、R、R_excl_dup、W、N。
- 類別定義（clean、bulk、stale、trap、buy、wait）放在可重用的函式，R081 沿用。
- A1–A5（計畫 §4.4）；G-A 判定（§4.5）由程式輸出 STOP／CONTINUE／INVALID。
- 拒絕 R045b（沿用 `replay46.check_source`）；不讀 `runs/R045_analysis/`。
- 產出 `audit.json`、`audit.md`、`agent_markets.csv`、`manifest.json`。

## Acceptance Criteria
- [ ] 以 R045b 為來源時拒絕（測試）。
- [ ] 類別函式在構造的 context 上正確（測試）。
- [ ] cluster bootstrap 以 agent-market 為單位（測試：重抽樣單位數 = agent-market 數）。
- [ ] G-A 規則在構造數值上判定正確（測試）。
- [ ] 本機 R011、R045a 上執行，40 個 agent-market 全部對應到 scores。

## Comments
- 2026-12-12：`runs/R080/`。G-A **CONTINUE**。A1 ρ = −0.647 [−0.825, −0.361]（40 個 agent-market）。A3 oracle-best 購買 no_stock 0.440 [0.385, 0.495]，其他有效購買 0.319，差 0.121 [0.048, 0.192]（觀察性風險訊號，未達 STOP）。A5：evaluation best 只能由 qty > 1 offer 達成 0 次；training-label 平手 149 次。測試 `tests/test_l1.py`。
