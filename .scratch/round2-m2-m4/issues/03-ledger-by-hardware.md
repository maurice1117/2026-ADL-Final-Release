# 03: 3090 單獨記帳與里程碑上限

**Status:** resolved
**Blocked by:** None (can start immediately)
**依據：** Round 2 修訂 D3、§5（2026-12-09 使用者核准）

## What to build
GPU 時數帳本依硬體分帳：Colab（或未標示的 GPU）計入 25 GPU-h 上限；實驗室 RTX 3090 另計，並對照「每個里程碑由使用者核准的時數上限」（M4-pilot 2.5 h、M4-main 16 h）。
- 硬體由 manifest 既有的 `gpu_model` 判定（含 "3090" → lab），不需要改舊 manifest。
- 里程碑上限放在一個 repo 內的設定檔（例如 `experiments/lab_caps.yaml`），由使用者修改；程式不得自行提高上限。
- `materialize --real` 與 `sft_run` 開跑前的預算檢查，依硬體選擇對應的帳本；超過上限拒絕並說明。
- **不修改 `adlresearch/report.py`**（避免與 ticket 02 衝突）；report 顯示兩本帳移到 ticket 04。提供一個函式回傳兩本帳的已用、上限與剩餘，供 04 使用。

## Acceptance Criteria
- [x] 第一輪 R010–R012（3090）不再計入 25 GPU-h 的 spent；帳本函式回傳兩本帳的已用與剩餘（測試驗證）。
- [x] 測試：混合硬體的合成 manifest；里程碑超過上限被拒絕；沒有設定上限的 lab 里程碑被拒絕並要求使用者設定。
- [x] 既有 `BudgetLedger` 的呼叫者行為不變（Colab 帳本），兩套測試全綠。
- [x] runbook 說明如何設定里程碑上限。

## Comments
- **Changed:** `budget.py` (`is_lab_gpu`, `load_lab_caps`, `BudgetLedger(hardware=)`, `LabLedger`, `ledger_for`, `ledger_summary`), `materialize.py` (`--real/--resume` pick ledger by detected GPU; `--lab-caps`), `sft_run.py` (same; milestone M1b/M3), new `experiments/lab_caps.yaml` (M4-pilot 2.5, M4-main 16.0), runbook section, tests `tests/test_ledger_hardware.py` + one in `test_sft_run.py`.
- **Tests:** full `pytest` (tests + training/tests): 255 collected, all pass, 1 skipped (includes the other session's analyzer tests in the working tree).
- **API for ticket 04:** `adlresearch.budget.ledger_summary(runs_dir, caps_path="experiments/lab_caps.yaml")` -> `{"colab": {spent, limit, remaining}, "lab": {milestone: {spent, cap, remaining}}}`; uncapped milestones with spend have cap/remaining `None`.
- **Unverified:** `materialize --real` CLI path on a real 3090 (no GPU here); `detect_gpu()` strings other than "3090". On a 3090, sft smoke/full (M1b/M3) are refused until the user adds caps.
