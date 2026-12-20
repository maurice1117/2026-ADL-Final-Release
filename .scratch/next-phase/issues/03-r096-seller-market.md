# 03: R096 市場設定與 seller 市場分析模組

**Status:** resolved
**Blocked by:** 02
**依據：** 計畫 §2.2、§2.4、§2.5、§2.6

## What to build
- `experiments/R096_seller_persona.yaml`：Phase 1、E1、`rotate: true`、seed 0、`milestone: NP-SELLER`；5 個 seller 席位（S-B0、S-B0t、S-A、S-B、S-C，全部 identity LoRA、thinking off），10 個公開 TA buyer。先確認 `adlresearch.materialize` 支援「同一個 LoRA、不同 persona 的多個 seller variant」加上 rotation；不支援就以新模組補上，不改既有行為。
- 新模組（例如 `adlresearch/sellermarket.py`），子命令 `check` 與 `analyze`：
  - 每個 seller、每個 rotation：利潤、售出單位、每單位利潤、seller 拿走的利得比例、按利得加權的平均上架回合、工具分布。
  - 沿用 Seller V1 §5 的 M1、M2、X1、X2（從 `adlresearch.seller_replay` import 定義，不重寫），改以市場中的決策為單位。
  - 目標價符合率（只描述）：成功的 `set_price` 中價格在 persona 目標價 ±2% 內的比例；目標價由 persona 檔與該市場的成本、list price 用程式重算。
  - 依 rotation 配對的「受測 − S-B0」利潤差，列 5 個值，不算 CI。
  - `analyze --gate`：只用 rotation 0，輸出計畫 §2.5 的 GO／NO-GO／INVALID。
- 支援 `--resume`：rotation 0 之後接續跑其餘 4 次。

## Acceptance criteria
- [x] assert：5 個 seller、10 個 buyer、5 個市場（rotation 0–4）；每個 seller 每個 rotation 30 個決策（計畫 §2.2、§2.5）。
- [x] dry-run 顯示每個 seller 在 5 次 rotation 中拿到 5 組不同的庫存。
- [x] gate 規則的測試：構造的資料上，no_call 21% → 不通過；X1 差 +3 個百分點 → 不通過；三個受測都不通過 → NO-GO；persona hash 不符 → INVALID。預期值由程式算。
- [x] 目標價符合率在構造的已知答案上正確（測試）。
- [x] `--mock-llm` 端到端：rotation 0 → gate → resume → analyze 全部跑通（標示為 mock）。
- [x] 完整 pytest 通過。

## Comments

2026-12-21：使用者核准 R095、R096，並把本 ticket 轉為 ready-for-agent。GPU 執行仍要等使用者把里程碑寫入 `lab_caps.yaml`。

2026-12-21（實作 session）：完成，Status → resolved（完整 pytest：728 passed, 16 skipped in 278.76s）。
- **差異與決定**：計畫假設每次 rotation 1 個市場、5 個 seller 同場；引擎預設 `ta_anchors: true` 會加 3 個 TA seller，8 個 seller 分成 2 個 partition，5 次 rotation = 10 個市場（約 2 倍 GPU-h，超過 `NP-SELLER` 4.5）。上層 session 決定走 `ta_anchors: false`（5 個市場、沒有 TA seller、沒有 standings／grade）。計畫 §2.2 由上層補一行。
- `adlresearch/config.py`：`ExperimentConfig.ta_anchors: bool | None = None`；未設定時 `model_dump`／`config_hash` 都不含該欄位。`adlresearch/materialize.py`：`materialize(..., ta_anchors=None)`，未設定時 economy 副本逐位相同；`expected_seats` 在 `ta_anchors is False` 時期望 0 個 TA anchor。回歸測試 `tests/test_np_materialize.py`（R010、R093a 的 economy 副本與舊寫法逐欄相同；R093a／b manifest 的 config_hash 仍相符；另測預設會是 10 個市場）。
- `experiments/R096_seller_persona.yaml`：Phase 1、E1、`rotate: true`、`ta_anchors: false`、seed 0、`NP-SELLER`、預算 4.5；5 個 seat（SB0、SB0t、SPA、SPB、SPC）、全部 identity LoRA 並釘 hash；persona 為 persona_1／persona_2／np_sp_a／np_sp_b／np_sp_c，hash 釘住。`materialize` 其餘行為不變（variant 帶不同 persona＋rotation 本來就支援）。
- 新模組 `adlresearch/sellermarket.py`（`check`、`analyze`、`analyze --gate`）：M1／M2／X1／X2 從 `seller_replay` 的 `score_row` 取用（市場決策為單位）；利潤、售出單位、每單位利潤、拿走的利得比例（利潤 ÷ 售出單位的 價值−成本）、按利得加權的第一次上架 tick、工具分布、目標價符合率（±2%，目標價由 persona 檔＋成本＋list price 重算）、受測 − S-B0 的逐 rotation 利潤差（5 個值，不算 CI）。summary 開頭寫明「沒有 TA 錨點，grade 不適用」，不讀 standings。
- gate（只用 rotation 0）：INVALID（工程檢查任一不過，含 persona hash 不符、每 seller 不是 30 個 turn、基礎設施失敗 ≥ 1%）；否則受測者通過 = no_call ≤ 20% 且 X1、X2 與 S-B0 的差 ≤ +2 個百分點；至少一個通過 GO，否則 NO-GO。
- `sellermarket check` 通過：5 個市場（rotation 0–4）、每個市場 5 個 seller seat＋10 個公開 TA buyer、沒有 TA seller；每個 seat 在 5 次 rotation 拿到 5 組不同庫存（讀 mock 引擎的 `your_stock`）。
- 測試 `tests/test_sellermarket.py`：spec 數字、config 規則、seat plan、庫存組、gate 規則（21% no_call → 不通過、X1 差 +3 點 → 不通過、三個都不通過 → NO-GO、邊界 20%／+2 點 → 通過、persona hash 不符 → INVALID；預期值由程式算）、目標價符合率已知答案、mock 端到端。
- **mock 的限制**：mock 引擎無法自己暫停，所以「rotation 0」是把完整 mock run 砍到第一個市場並把 manifest 設成 `interrupted`；續跑用引擎自己的 `run_economy.py --resume ... --mock-llm`（確實補回 rotation 1–4）。真正的 `--stop-after-markets 1` ＋ `materialize --resume` 路徑沿用既有程式，只在 GPU 上跑過；mock 輸出全部標示 MOCK，不是結果。
- 給 ticket 04 的提醒：`NP-SELLER` 與 `NP-CAL` 要由使用者寫入 `lab_caps.yaml`；R096 第一段 `--stop-after-markets 1`，之後 `python -m adlresearch.sellermarket analyze --gate`，GO 才 `--resume`。

