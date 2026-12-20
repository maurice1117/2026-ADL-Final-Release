# 01: R095 buyer 校正：設定與 CPU 檢查

**Status:** resolved
**Blocked by:** None
**依據：** 計畫 §1

## What to build
- `experiments/R095a_l1_market.yaml`、`R095b_l1_market.yaml`：由 R093a／b 複製，只把 item 檔改成 E1（`scenarios/public/items_example.json` 與它的 sha256）、`run_id`、`milestone: NP-CAL`、hypothesis 文字。R093 adapter 的路徑與 sha256 不變。
- `adlresearch.l1market` 增加 `--study R095`（check 與 analyze），沿用 R093 的配對規則與輸出；不改既有 study 的行為。
- 分析輸出另外附上診斷的 buyer 拆解（付給 seller 的價差、低品級損失、沒買到、浪費），可重用 `tmp/next_phase/diag.py` 的邏輯，移進版控內的模組。

## Acceptance criteria
- [x] `python -m adlresearch.l1market check --study R095` 通過：兩個設定只差席位組；和 R093a／b 只差 item 檔、run_id、milestone（用程式比對並寫成測試）。
- [x] R095a／b 的 item 檔 sha256 等於 `items_example.json` 的實際 sha256（測試用程式計算）。
- [x] `--mock-llm` 端到端跑通兩場，analyze 產出 summary（標示為 mock，不可當結果）。
- [x] 以 R045b 為來源時拒絕（既有測試仍通過）。
- [x] 完整 pytest 通過。

## Comments

2026-12-21：使用者核准 R095、R096，並把本 ticket 轉為 ready-for-agent。GPU 執行仍要等使用者把里程碑寫入 `lab_caps.yaml`。

2026-12-21（實作 session）：完成，Status → resolved。
- 新增 `experiments/R095a_l1_market.yaml`、`R095b_l1_market.yaml`（由 R093a／b 轉換）：只差 item 檔（E1）、run_id、milestone `NP-CAL`，以及 hypothesis／baseline／variables／success_criteria 文字中的 run id 與問題描述；R093 adapter、persona、席位、seed 不變。測試逐欄比對。
- `adlresearch/l1market.py`：新增 `--study R095`（check、analyze）；E1 放在 `UNREGISTERED_ECONOMIES`（不進 `ECONOMIES`，既有 `test_r087_registered_numbers` 不受影響）、`STUDY_MILESTONE`、`DECOMP_STUDIES`、`calibration()`（計畫 §1.5 的 $200 規則，只是資源分配規則）。既有 study 的輸出不變；只有 mock 的 run 多一行 MOCK 標示。
- 新模組 `adlresearch/buyerdecomp.py`（由 `tmp/next_phase/diag.py` 的 buyer 部分移入，拒絕讀 R045b／R045_analysis）：C* − surplus = 付給 seller 的價差 + 浪費 + 低品級損失 + 沒買到 + 殘差；mock 資料上殘差 = 0。
- 注意：E1 item 檔的 sha256 要用專案的 `hash_path`（CRLF 正規化）：`sha256:9b3cdca4…eb3c`，不是原始位元組的 sha256。
- 測試 `tests/test_np_cal.py`（預期值由程式算；E1 的 sha 用 `hash_path` 重算）；`check --study R095` 通過；`--mock-llm` 兩場＋analyze 跑通，輸出標示 MOCK（`tmp/np_mock/R095_analysis/`，不可當結果）。
- 完整 pytest 通過：728 passed, 16 skipped（最後一次，含 ticket 03）。
