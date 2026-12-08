# Experiment Tracker — Round 1（B0–B3 Baseline）

計畫：`refine-logs/EXPERIMENT_PLAN.md`。GPU-h 為 [估]，M1 後校正。上限（建議）：25 GPU-h [待確認]。

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| R000 | M0 | sanity | mock-llm dry-run，P1/P2，四組 | E1 | 座位分配、錨點計算 | MUST | TODO | 0 GPU；確認 `market_count: max` |
| R001 | M0 | sanity | Analyzer v0 跑在 mock 輸出 | E1 | §7 表格產出 | MUST | TODO | 0 GPU |
| R002 | M0 | data | 官方資料稽核 notebook | Train | token 長度、tool 格式、persona/thinking、outcome | MUST | TODO | 0 GPU |
| R003 | M0 | data | 生成 E2、E3、H1–H3 | — | 生成統計、雜湊值 | MUST | TODO | Holdout 雜湊值寫在此處後凍結 |
| R010 | M1a | baseline | B0 seller（3 複本）+ TA | E1，rotate off | 錨點分數、no_call、每市場時間、SD | MUST | TODO | ≈ 2 個市場 |
| R011 | M1a | baseline | B0 buyer（3 複本）+ TA | E1，rotate off | 同上 | MUST | TODO | ≈ 1 個市場 |
| R012 | M1b | sanity | SFT smoke（64 條、30 step）+ vLLM 載入 + 3×3 市場 | Train / E1 | 記憶體峰值、tok/s、adapter 是否生效、parse | MUST | TODO | ≈ 0.5 GPU-h |
| R020 | M2 | persona | Strategy persona v1（seller、buyer） | 依據 R010/R011 | 每條規則對應的失敗類別 | MUST | TODO | 0 GPU；凍結後記錄雜湊值 |
| R030 | M3 | train | Official-SFT seller | Train（95/5） | val-loss | MUST | TODO | 1.5–4 GPU-h |
| R031 | M3 | train | Official-SFT buyer | Train（95/5） | val-loss | MUST | TODO | 1.5–4 GPU-h |
| R040 | M4 | main | B0–B3 seller 同場（12 + 3 TA） | E1，rotate on，15 個市場 | 錨點分數、相對 TA 差、失敗分類 | MUST | TODO | 4–7.5 GPU-h |
| R041 | M4 | main | B0–B3 buyer 同場（12 + 3 TA） | E1，rotate on，10 個市場 | 同上 | MUST | TODO | 2.5–5 GPU-h |
| R050 | M4+ | robustness | B0–B3 兩角色 | E2、E3，rotate off | 同上 | NICE（結果模糊時才跑） | TODO | ≈ 10 個市場 |
| R060 | M5 | confirm | 勝出組單獨 + TA | E1 | 錨點分數 | NICE | TODO | 檢查同場干擾 |
| R061 | M5 | robustness | 勝出組 vs 腳本對手 | E1 | 相對差 | NICE | TODO | |
| R070 | M5 | wiki | 更新 Research Wiki（experiments、claims） | — | — | MUST | TODO | AGENTS.md #8 |
