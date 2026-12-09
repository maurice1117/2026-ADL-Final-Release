# 05: （NICE）多個市場共用一個 vLLM 並行的可行性評估

**Status:** ready-for-agent
**Blocked by:** None (can start immediately)
**依據：** Round 2 修訂 §7（每市場 44–48 分鐘，M4-main 約需 2 天 GPU）

## What to build
只做評估，不修改 `adlmarket/`：閱讀引擎與 `run_economy`，回答
1. 同一個 economy 內的市場是循序還是並行？一個市場內同一 tick 的 agent 呼叫是循序還是並行？
2. 能否用既有參數，或以兩個 `run_economy` 程序共用一個 vLLM server 的方式並行？會不會互相干擾結果（seed、輸出目錄、manifest、GPU-h 計算）？
3. 依 R010/R011 `inference.jsonl` 的 token 用量與 wall time，估計 3090 上並行 2–3 個市場的加速比與 KV cache 是否足夠。

## Acceptance Criteria
- [ ] 在本票 Comments 寫出結論：可行／不可行、需要的改動、預估省下的時數、風險；每個結論附程式位置或資料依據。
- [ ] 不修改任何程式碼；不執行 GPU 工作。
