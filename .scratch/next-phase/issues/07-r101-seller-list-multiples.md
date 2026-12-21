# 07: R101 seller list 倍數組合在 E6：persona、設定、分析

**Status:** resolved
**Blocked by:** None
**依據：** `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_02.md` §1.2、§2（使用者 2026-12-21 核准）

## What to build
- `adlresearch.sellerpersona`：新增 SP-D（起跳 1.3 × list）與 SP-E（1.15 × list）。文字和 `personas/np_sp_c2.md` 只差第 1 條的倍數。產生 `personas/np_sp_d.md`、`personas/np_sp_e.md` 並登記（`np_sp_d`、`np_sp_e`；只新增 entry）。既有三個已凍結檔案的內容與 hash 不得改變。
- `experiments/R101_seller_persona.yaml`：同 `R096_seller_persona.yaml`，改 `run_id: R101`、`milestone: NP-SELLER2`、`compute_budget_gpu_h: 5.5`、item 檔 `scenarios/generated/items_E6.json`（用專案的 `hash_path`）；席位 S-B0（官方 persona_1）、S-C（`np_sp_c2`）、S-D、S-E、S-A（`np_sp_a`）。`ta_anchors: false`、`rotate: true`、seed 0、phase 1。
- `adlresearch.sellermarket`：`check`／`analyze`／`analyze --gate` 加 `--study R101`（預設維持 R096，R096 的行為與輸出不變）。目標價：S-C／S-D／S-E 是各自倍數 × list；S-A 沿用表（成本相符才套用，否則 1.5 × list）。gate 的受測者是 S-C、S-D、S-E，baseline 是 S-B0；門檻不變（no_call ≤ 20%，X1、X2 差 ≤ +2 個百分點）。
- R101 另外回報：S-A 套用 E1 表價格的商品數，以及其中價格高於 E6 buyer 價值的數量（每個 rotation 與合計）。
- `docs/research/LAB_3090_RUNBOOK.md` 加一節 R101（接在第 9 節後；注意 `tests/test_seller_replay.py` 的第 8 節檢查不可被破壞）。流程同 R096：rotation 0 → `analyze --gate --study R101` → GO 才 `--resume` → 打包、複製到 Windows 桌面。

## Acceptance criteria
- [x] assert：SP-D、SP-E 與 `np_sp_c2` 只差倍數（1.3、1.15 對 1.5）；每份 ≤ 8,000 字元；`np_sp_a`、`np_sp_b`、`np_sp_c`、`np_sp_c2` 的 registry hash 不變（測試）。
- [x] `sellermarket check --study R101`：5 個市場、每場 5 個 seller ＋ 10 個公開 TA buyer、沒有 TA seller、每個席位 5 組不同庫存。
- [x] R096 的既有測試全部照舊通過；`analyze`（不帶 `--study`）對 R096 的輸出不變。
- [x] gate 規則對 R101 的構造測試（受測者是 S-C／S-D／S-E）；暫停中的 run 從 `engine_out` 讀取（沿用既有修正）。
- [x] S-A 誤用統計在構造資料上正確；E6 的靜態數字和 `sellerpersona collisions` 一致（同編號同成本 5 種、高於價值 1 種）。不一致就停下來回報。
- [x] `--mock-llm` 端到端：rotation 0 → gate → resume → analyze（標示 MOCK）。
- [x] 完整 pytest 用 `pytest -o addopts=''` 跑完並貼出統計行。注意：本機 `experiments/lab_caps.yaml` 有使用者未 commit 的修改，會讓 `tests/test_ledger_hardware.py::test_repo_caps_file_is_user_approved_values` 失敗；這一個失敗與本 ticket 無關，不要改那個檔或那個測試，回報即可。

## Comments

### 2026-12-21 實作結果（CPU，未 commit）
- 新增／修改：`adlresearch/sellerpersona.py`（SP-D、SP-E，`LIST_MULTIPLE`）、`personas/np_sp_d.md`、`np_sp_e.md`（已用 registry 凍結，只新增 entry；`np_sp_a/b/c/c2` 的檔案與 hash 不變）、`experiments/R101_seller_persona.yaml`（宣告 5.5、E6 以 `hash_path` 固定）、`adlresearch/sellermarket.py`（`Study` 與 `--study R101`；預設仍是 R096）、`docs/research/LAB_3090_RUNBOOK.md` 第 10 節、`tests/test_sellermarket_r101.py`。
- `sellermarket check --study R101`：5 個市場、每場 5 個 seller + 10 個公開 TA buyer、無 TA seller、每個席位 5 組不同庫存。
- R096：既有測試沒改就通過；另外用 HEAD 的舊模組對同一份 mock 資料比較，`analyze` 與 `analyze --gate` 的 summary.json、summary.md 完全相同（一次性比對，沒有留在 repo）。R096 的 records 不含新欄位。
- 目標價：S-C／S-D／S-E 是 1.5／1.3／1.15 × list（測試檢查倍數與 persona 文字一致）；S-A 表價在成本相符時套用，否則 1.5 × list。gate 的受測者是 S-C、S-D、S-E，門檻不變。
- S-A 誤用統計：回報每個 rotation、各 rotation 相加、不重複商品三種。**注意定義：** 席位的庫存涵蓋大部分商品，同一商品會在多個 rotation 出現，所以「各 rotation 相加」（mock 資料 23 與 3）大於靜態數字；「不重複商品」是 5 與 1，和 `sellerpersona collisions`（E6：同編號同成本 5 種、高於價值 1 種：P72）一致。
- `--mock-llm` 端到端（rotation 0 → gate → engine `--resume` → analyze）在測試中通過，CLI 也跑過一次（輸出標示 MOCK）。
- 完整 pytest（`-o addopts=''`）：`759 passed, 16 skipped in 381.00s`。中途有一次整套跑出 `test_ledger_hardware.py::test_repo_caps_file_is_user_approved_values` 失敗（`lab_caps.yaml` 的本機修改，與本 ticket 無關），後來的整套都通過；另一次 `test_check_runs_end_to_end_on_the_engine` 失敗，原因是 `tmp/sellermarket_check` 暫存目錄被其他程序同時使用，單獨重跑通過；R101 的 check 現在用自己的暫存目錄。
- 沒有發現 spec 數字與實際結果不符。
