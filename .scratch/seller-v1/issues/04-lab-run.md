# 04: 實驗室執行路徑

**Status:** resolved
**Blocked by:** 01
**依據：** 計畫 §2、§4（次要描述）、§6（工程檢查）、§7、§8

## What to build
- 研究者可以在實驗室 3090 上用一個指令跑完 R090 的 1,080 筆生成。生成透過 engine 的 `LLMPolicy`（重用 `diag.generate_one`），解碼設定和市場相同，thinking off。
- 啟動前檢查：`lab_caps.yaml` 有 milestone `SR-V1` 才放行，沒有就拒絕；persona hash 一致；來源不是 R045b。
- 記錄 GPU-h 和 manifest（commit sha、persona hash、計畫 §5–§6 的登記 hash），超過上限就停下。
- 中斷後可以 resume，不會重複生成。
- C0-drift 檢查：S1 生成回報的 input_tokens 和 R010 錄到的值相同的比例（門檻見 §6）。可行的話，先在 CPU 上用 tokenizer 做預檢（沿用 `replay46.precheck` 的做法）。
- **條件項：** 計畫 §4 的 TA context 次要描述（30 個 context，S1 與 S2b，每個 2 次）。**等使用者決定計畫 §11 第 5 項**；決定保留才實作，而且只在主分析完成、剩餘上限 ≥ 0.3 GPU-h 時執行。

## Acceptance criteria
- [x] mock client 跑完 1,080 筆，輸出格式可以直接交給 03 的 summarize（測試）。
- [x] 沒有 `SR-V1` 上限時拒絕啟動（測試）；程式不會寫入 `lab_caps.yaml`。
- [x] resume：中斷後重跑不重複、不遺漏（測試）。
- [x] 基礎設施失敗會被記錄，並計入 §6 的 < 1% 條件。
- [x] 不使用 L1 的預算或設定。

## Comments

2026-12-13（Sonnet）：完成（TA 次要描述條件項**未實作**，只留說明）。`seller_replay.py`（ticket 04 區段），測試累計 36 個全過。
- CLI：`python -m adlresearch.seller_replay {prepare|precheck|run|summarize}`。`prepare`（CPU，不碰 caps）、`precheck`（要 tokenizer，不耗 GPU，比對 90 個重建 prompt 與錄到的 input_tokens）、`run`（vLLM；先過 `check_launch`，`lab_caps.yaml` 沒有 `SR-V1` 就丟 BudgetExceeded；precheck.json 要通過且 tasks_hash 一致）、`summarize`（CPU，本機可獨立重算）。
- mock client 跑完 1,080 筆，`generations.jsonl` 直接餵 `summarize`；resume 不重複不遺漏（測試：第一次連續 10 次 infra 失敗中止，續跑只補缺的）；infra 失敗全部保留在檔案內，infra 率用「所有嘗試」計算（比只看最終資料嚴格）。
- 加了一條計畫沒有的工程檢查 `all_generations_present`（不是 1,080 筆 → INVALID），避免殘缺資料被判定。
- **預估（需使用者知道）：** `prepare` 的 prefill-only 下限 = **1.00 GPU-h**（90 context 的錄到 input_tokens 合計 × 12 / 5,200 tok/s），不含 vLLM 啟動（預設 10 分鐘 = 0.17）與 decode。計畫 §7 估 0.6–1.2；上限 1.5 還夠，但沒有太多餘裕。同一 context 的 4 次 sample 共用 prefix，vLLM 若開 prefix caching 會省，實際以實測為準；`run` 超過 `--budget-gpu-h` 會自己停。
- 本機沒有 `transformers`，`precheck` 只在 mock counter 下測；真實 token 比對要在實驗室機做（runbook 的第一步）。
- TA 次要描述：未實作，`run` 沒有對應介面；使用者決定後可另開 ticket。
