# Experiment Tracker — Round 1（B0–B3 Baseline）

計畫：`refine-logs/EXPERIMENT_PLAN.md`。GPU-h 為 [估]，M1 後校正。上限（建議）：25 GPU-h [待確認]。

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| R000 | M0 | sanity | mock-llm dry-run，P1/P2，四組 | E1 | 座位分配、錨點計算 | MUST | TODO | 0 GPU；確認 `market_count: max` |
| R001 | M0 | sanity | Analyzer v0 跑在 mock 輸出 | E1 | §7 表格產出 | MUST | TODO | 0 GPU |
| R002 | M0 | data | 官方資料稽核 notebook | Train | token 長度、tool 格式、persona/thinking、outcome | MUST | DONE (2026-12-07, commit ae8fb92) | 0 GPU。2299 筆，有效 2236（63 筆 assistant_empty）。整條軌跡 token P50/P95：seller 26.9k/125k、buyer 38.4k/175k（>16k：seller 903/1208、buyer 879/1091）。tool call 全為 OpenAI 結構化格式，需轉成 qwen3_coder；呼叫內容 99.7% 合法（其餘為缺參數、混入推理文字等）。history window 6/12/4 = seller 942/216/50、buyer 903/108/80（現行 6）；persona 段落 100%（seller 25 種、buyer 27 種）。reasoning_content：seller 5688、buyer 7466 則訊息；train:false：seller 592、buyer 1846 則。deal rate 0.99。id 前綴分 10 群、跨兩個角色（待確認是否為市場）。 |
| R003 | M0 | data | 生成 E2、E3、H1–H3 | — | 生成統計、雜湊值 | MUST | TODO | Holdout 雜湊值寫在此處後凍結。sha256（`scenarios/generated/items_*.json`，登記於 `experiments/frozen_registry.json`）：E2 `52b6e33e976c8ce37612b4591dc5c6d7b822479b46e36017157fe792f7891151`；E3 `2241d1a0b4ff1e40acd7c23520e1105e07ca958c598ab2228ed39c5a4bfea03f`；H1 [holdout] `de2138df933bb38b3c7de64ccda6618524cc43bed9167f0813a541113da8c5b5`；H2 [holdout] `1b3177c521986c7a5d09e159be3264488c6070a2cad8d2ad1daaa307260c4a76`；H3 [holdout] `523d17e81efe856ef4c8215e4915888c613c76e99aaf1dbaa62998df42067ad9` |
| R010 | M1a | baseline | B0 seller（3 複本）+ TA | E1，rotate off | 錨點分數、no_call、每市場時間、SD | MUST | TODO | ≈ 2 個市場；2026-12-08 起改在實驗室 RTX 3090（WSL2）跑，見 docs/research/LAB_3090_RUNBOOK.md |
| R011 | M1a | baseline | B0 buyer（3 複本）+ TA | E1，rotate off | 同上 | MUST | TODO | ≈ 1 個市場 |
| R012 | M1b | sanity | SFT smoke（64 條、30 step）+ vLLM 載入 + 3×3 市場 | Train / E1 | 記憶體峰值、tok/s、adapter 是否生效、parse | MUST | TODO | ≈ 0.5 GPU-h（A100）；改在實驗室 RTX 3090 以 `adlresearch.sft_run` 執行 |
| R020 | M2 | persona | Strategy persona v1（seller、buyer） | 依據 R010/R011 | 每條規則對應的失敗類別 | MUST | TODO | 0 GPU；凍結後記錄雜湊值 |
| R030 | M3 | train | Official-SFT seller | Train（95/5） | val-loss | MUST | TODO | 1.5–4 GPU-h |
| R031 | M3 | train | Official-SFT buyer | Train（95/5） | val-loss | MUST | TODO | 1.5–4 GPU-h |
| R040 | M4 | main | B0–B3 seller 同場（12 + 3 TA） | E1，rotate on，15 個市場 | 錨點分數、相對 TA 差、失敗分類 | MUST | TODO | 4–7.5 GPU-h |
| R041 | M4 | main | B0–B3 buyer 同場（12 + 3 TA） | E1，rotate on，10 個市場 | 同上 | MUST | TODO | 2.5–5 GPU-h |
| R050 | M4+ | robustness | B0–B3 兩角色 | E2、E3，rotate off | 同上 | NICE（結果模糊時才跑） | TODO | ≈ 10 個市場 |
| R060 | M5 | confirm | 勝出組單獨 + TA | E1 | 錨點分數 | NICE | TODO | 檢查同場干擾 |
| R061 | M5 | robustness | 勝出組 vs 腳本對手 | E1 | 相對差 | NICE | TODO | |
| R070 | M5 | wiki | 更新 Research Wiki（experiments、claims） | — | — | MUST | TODO | AGENTS.md #8 |
