# 04: R042、R043 實驗設定與 persona 登記流程

**Status:** resolved
**Blocked by:** 01, 02, 03
**依據：** Round 2 修訂 §3、§5、§6

## What to build
- `experiments/R042_buyer_pilot.yaml`：M4-pilot，E1，`rotate: false`，`--repeats 2`；variants B0（identity LoRA + 官方 persona）× 3、B1（identity LoRA + `personas/strategy_v1_buyer.md`）× 3；TA 錨點 3 + 補位 1；`compute_budget_gpu_h` 2.5；里程碑 M4-pilot；AGENTS.md #4 欄位完整。
- `experiments/R043_buyer_main.yaml`（或 E2、E3 各一份，視 materialize 是否支援一份 config 跑兩個 item list）：E2 × 8、E3 × 8，其餘同 R042；上限 16 h。
- persona 登記：寫好 persona 後一行指令登記到 `frozen_registry`（kind persona），之後檔案若被修改，`check_launch` 拒絕執行。若既有指令已能做到，只寫進 runbook，不新增程式。
- **persona 檔本身不屬於本票**；測試用替代 persona 驗證流程，不得提交替代 persona 到 `personas/`。

## Acceptance Criteria
- [x] 以替代 persona 執行 `--dry-run-only`：R042 座位符合 3 B0 + 3 B1 + TA（錨點 3、補位 1），每個 economy 1 個 buyer 市場；R043 相同。
- [x] persona 未登記或 hash 不符時，dry-run 被拒絕（測試）。
- [x] 預算檢查走 03 的 lab 帳本與里程碑上限。
- [x] report 的帳本段落分開顯示兩本帳（Colab 25 GPU-h、3090 各里程碑上限），使用 03 提供的函式；golden file 更新。
- [x] runbook 新增 R042 → gate → R043 的執行步驟（含 preflight、report、sync pack）。
- [x] 兩套測試全綠。

## Comments
- **Changed:** new `experiments/R042_buyer_pilot.yaml`, `R043a_buyer_main_E2.yaml`, `R043b_buyer_main_E3.yaml`; `adlresearch/launch.py` (persona under `personas/` must be frozen, kind persona); `adlresearch/registry.py` (`python -m adlresearch.registry register NAME PATH --kind persona`); `adlresearch/report.py` (two ledgers via `ledger_summary`; `discover_run_ids` now also finds 3090 runs); runbook §4; golden files; `tests/test_round2_configs.py` (12 tests).
- **E2 and E3 cannot share one config:** `ExperimentConfig.item_list` is a single ref, so R043 is two configs (`R043a` E2, `R043b` E3), 8 h declared each; both use milestone M4-main, so together they equal the 16 h cap and the second run's check subtracts the first's actual hours.
- **Seat dry-run (`run_all(mock_run=False)` with a stand-in persona, mock engine, test `test_dry_run_seats`):** R042 -> 2 markets for `--repeats 2` (1 buyer market per economy), R043a/R043b -> 8 markets for `--repeats 8`. Each market: 10 buyers = B0 x3 + B1 x3 + 4 TA (3 anchors + 1 padding); expected students 6, TA anchors 3. The real configs cannot dry-run yet because `personas/strategy_v1_buyer.md` does not exist (the user writes it); `test_real_config_refused_until_persona_exists` confirms the refusal.
- **Refusal tests:** `test_unregistered_persona_refused` (`not frozen`), `test_modified_persona_refused` (`hash mismatch`). Existing `_resolve` already caught modified registered files; the new rule closes the gap that an *unregistered* persona silently passed. Scope of the rule: persona paths under `personas/` only (official example persona and tests' tmp personas are unaffected).
- **Persona registration:** added a small CLI (no existing one-liner; only `FrozenRegistry.register` in Python). Documented in the runbook §4.1.
- **Budget:** no new budget code. `materialize --real` already routes through `ledger_for` (ticket 03); dry-run uses the Colab ledger as before.
- **Golden diff (all 4 files, additive only):** `mock_run.md`/`mixed.md`: the 帳本 line gets the suffix "（Colab 帳；不含 3090）" and a new "實驗室 3090 帳" block showing 無資料; `mock_run.json`/`mixed.json`: new `"ledger": {"lab": {}}`. No other lines changed (those fixtures have no 3090 manifests). The lab table with real numbers is covered by `test_report_shows_both_ledgers`.
- **Tests:** full `pytest`: 270 passed, 1 skipped (baseline 258 + 12 new).
- **Not done / unverified:** no real GPU run; real R042/R043 dry-runs wait for the user's persona + registration; metrics pooling of `runs/R043a runs/R043b` is documented from the metrics docstring (blocks keyed by run_id) but not run end to end.
