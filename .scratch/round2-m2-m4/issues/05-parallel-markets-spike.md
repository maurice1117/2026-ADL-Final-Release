# 05: （NICE）多個市場共用一個 vLLM 並行的可行性評估

**Status:** resolved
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

## Comments

### 結論（評估，未改程式、未跑 GPU）

**判定：可行，且引擎已內建，不需要「兩個 `run_economy` 程序」。但單靠 3090 的並行加速有限：預估約 1.2–1.4×（16 市場 ~13 h → ~9.5–11 h，省 ~2–3.5 h），不是 2×。**

#### Q1 循序還是並行
- economy 內市場：預設**循序**。`RunConfig.parallel_markets: int = 1`（`adlmarket/config.py:464`）；`engine.run_all` 在 `workers == 1` 時逐一 `play_and_record`，>1 時用 `ThreadPoolExecutor(parallel_markets)` 同行程並行（`adlmarket/engine.py:360-373`）。`docs/CONFIG.md:17` 已記載。R010 的 materialized config 未設此鍵 → 兩個市場是循序跑的。
- 市場內同 tick：**並行**，但上限 `max_workers=8`（`config.py:461`、`engine.py:167,223`）。每 tick 15 個 agent（5 賣 + 10 買）同時決策 → 實際分成約 2 批（8 + 7），tick 時間 ≈ 兩批最慢呼叫之和。資料：每市場 30 tick × 15 calls = 450 calls；R010 每 tick 最慢呼叫加總 e0_m0 2385 s、e0_m1 2248 s（占市場 wall ~2890 s 的大部分）。

#### Q2 能否並行、會不會互相干擾
- **用既有參數即可**：在 economy.yaml 設 `parallel_markets: 2`（或 3）。單一程序、單一 vLLM，並發呼叫數 = `parallel_markets × max_workers`（`config.py:462-463`）。`materialize.py` 以 `configs/economy.yaml` 為底複製後編輯（約 118、195 行），需確認/新增從 materialize 輸入傳遞此鍵的方式（目前 materialized/R000/economy.yaml 沒有此鍵）。
- **不建議兩個 `run_economy` 程序共用 vLLM**：`VLLMCluster` 發現 port 已有服務會拋錯（`serving.py` `already serving`），第二個必須 `--no-launch-vllm`；兩個程序各自記 manifest，GPU-h = 各自 wall × gpu_count（`materialize.py:384`），同一張卡被**重複計算 2×**，ledger 失真；輸出目錄 `runs/<run_id>` 也要各自獨立。
- **結果互不干擾（程式面）**：
  - 隨機性按市場獨立：`random.Random(f"market:{seed}:{seed_id}")`（`engine.py:133`）、`values:{seed_id}`、`order:{seed_id}`（`market.py:297,316`），與執行順序無關。
  - 輸出：每市場自己的目錄 `markets/<id>/`（`engine.py:138`）；共用的 `inference.jsonl`、`scores.jsonl` 以全域 `_WRITE_LOCK` 附加（`engine.py:41-44`）；`standings` 在 lock 內以原子寫入更新（`engine.py:350-352,394`）。`--resume` 以每市場 `scores.json` 判定完成（`engine.py:345-347,410`），並行時仍正確（半途市場整個重跑）。
  - 單一程序 → 單一 manifest、GPU-h 只算一次（wall×1 GPU），較少時數即實質節省。
  - 例外風險：(a) 一個市場拋例外會取消其餘（`engine.py:367-373`），並行下失敗損失更大（多個進行中市場半途作廢）；(b) `parallel_markets` 變動不影響 `plan.json`，resume 不會被擋（OK）；(c) `seed` 傳給 vLLM（`policies.py:213`）：批次組成改變後 vLLM 取樣不保證逐位元重現（循序跑本來也不保證，因 batch 組成隨時間變）→ 結果非逐位元可重現，統計上等價；(d) 每個 `chat` 有每模型的 gate lock（`client.py:155-201`，用於 `min_call_interval`，預設 0），不構成瓶頸。

#### Q3 加速比與 KV cache（依 R010/R011 inference.jsonl）
實測（皆 `cached_input_tokens = 0`，即沒有前綴快取的收益）：
| | 呼叫 | 平均輸入 tok | 最大輸入 | 平均輸出 | 平均 wall/呼叫 |
|---|---|---|---|---|---|
| R010 e0_m0 | 450 | 18.6k | 25.7k | 519 | 38.5 s |
| R010 e0_m1 | 450 | 17.3k | 23.9k | 497 | 35.3 s |
| R011 e0_m0 | 448 | ~14.9k | — | ~510 | 33.8 s |
每市場約 7–8.4M 輸入 token、23 萬輸出 token；輸入:輸出 ≈ 35:1。

- **瓶頸判讀**：目前同時只有 ≤8 個序列。輸出 token 平均 ~100 tok/s 總吞吐（約 12 tok/s/序列）偏低；而每次呼叫要 prefill ~18k token 且無前綴快取，prefill 為算力瓶頸（不隨並行增加而變快），decode 才是受益於更大 batch 的部分。依此粗估 prefill 與 decode 各約佔一半 → 並行最多把 decode 部分攤平，總加速 **~1.2–1.4×（2 市場），3 市場邊際遞減且受 KV 限制**。這是以資料推估，並非實測；真實值需一次 pilot。
- **KV cache**：`configs/models.yaml` 註解稱 ~250k token KV（gpu_memory_utilization 0.85，24 GB）。單市場 8 並發 × ~19k ≈ 150k（尚可）；2 市場 16 並發 × ~19k ≈ 300k、峰值（25k）更高 → **超過 250k，vLLM 會排隊/搶佔（recompute）**，抵銷增益。因此 2 市場時應下修 `max_workers` 使總並發 ≈ 8–12（例如 `parallel_markets: 2, max_workers: 5`）；3 市場不可行（≥15 並發超 KV）。`max_num_seqs=64`（`models.yaml`）不是限制。此 250k 數字是註解值，未由 vLLM log 驗證。
- **更便宜的槓桿**：目前 15 agent 被 `max_workers=8` 切成兩批、tick 時間 = 兩批慢者之和；`max_workers: 12` 即可減少 tick 內的批次空等（吞吐不變，但消除 straggler 尾巴，不需 parallel_markets）。同樣受 KV 限制。

#### 需要的改動（交使用者決定）
1. 讓 materialize/economy 設定能帶 `parallel_markets`（與 `max_workers`）；零引擎改動。
2. Pilot（~1 h GPU）：2 市場、`parallel_markets=2, max_workers=5`，比較每市場 wall 與 R010 的 ~48 分鐘；同時讀 vLLM log 的 KV cache 實際 token 數與 preemption 次數。
3. 若 vLLM 版本支援，評估對 Qwen3.5 混合注意力開啟 prefix caching（`cached_input_tokens=0` 顯示目前無效）— 這才是可能的大幅節省（輸入占 97% token），但為新技術，依 AGENTS.md #3 須先向使用者說明。

#### 預估與風險
- 16 市場：循序 ~13 h；2 市場並行預估 ~9.5–11 h（省 ~2–3.5 h）；若 pilot 顯示 prefill-bound，則可能 <1.15×，不值得。
- 風險：KV 搶佔導致變慢/逾時（`call_timeout=120`，單呼叫 wall 已最長 110 s，並行後更易超時重試）；單一例外取消所有進行中市場；結果不逐位元重現；若誤用雙程序則 GPU-h ledger 2× 計算。
