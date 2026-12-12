# 04: 實驗室執行路徑

**Status:** ready-for-agent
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
- [ ] mock client 跑完 1,080 筆，輸出格式可以直接交給 03 的 summarize（測試）。
- [ ] 沒有 `SR-V1` 上限時拒絕啟動（測試）；程式不會寫入 `lab_caps.yaml`。
- [ ] resume：中斷後重跑不重複、不遺漏（測試）。
- [ ] 基礎設施失敗會被記錄，並計入 §6 的 < 1% 條件。
- [ ] 不使用 L1 的預算或設定。

## Comments
