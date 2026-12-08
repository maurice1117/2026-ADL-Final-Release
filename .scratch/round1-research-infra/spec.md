# Spec — Round 1 最小可行 Research Infrastructure（B0–B3 診斷型 Baseline）

Status: ready-for-agent
Date: 2026-12-07
依據：`docs/research/PROBLEM_ANALYSIS.md`（含 §8 已確認決策 D1–D4）、`refine-logs/EXPERIMENT_PLAN.md`（Round 1 B0–B3）、`refine-logs/EXPERIMENT_TRACKER.md`、`docs/SUBMISSION.md`、`training/README.md`（模板）、`adlmarket/`（TA 引擎，不可修改）。

> 本文件只定義規格，不含實作。所有 GPU 數字仍屬 [估]，以 M1 量測校正。

---

## Problem Statement

我要在固定引擎（`adlmarket`）、固定 base model（Qwen3.5-4B）與固定解碼設定下，訓練出 seller 與 buyer 兩個 LoRA，並在 P1／P2 穩定勝過 TA 錨點（D1）。但在提出任何訓練方法之前，我必須先知道 base model 失敗在哪裡（AGENTS.md #2），而目前 repo 只有 TA 提供的引擎與評分工具，沒有任何：

- 官方訓練資料（`miulab/ADL26W-final-train`）的載入、驗證與格式稽核流程；已知它與現行環境有明顯分布落差（history 12 vs 6 turns、預算 $150 vs $517、多件遞減價值 vs 只有第 1 件有價值…），而 tool-call 格式是否與 `qwen3_coder` 一致仍未知。
- 可重現的 SFT pipeline，也沒有能同時滿足「Colab 上正式跑」與「最終提交 `training/` + `download.sh` + README 可從零重現（失敗 = 0 分）」的程式結構。
- 能把 B0–B3 四組放進同一次 `run_economy`、在 Colab 上跑完並把結果存回 Drive 的評估流程。
- 能把 `transcript.jsonl`／`events.jsonl`／`inference.jsonl`／`scores.jsonl` 轉成錨點分數、成對差、bootstrap CI 與失敗分類（F1–F7）的分析工具。
- 實驗設定、雜湊值（persona、LoRA、item list、engine commit）的記錄機制，導致結果無法追溯。
- 從 repo 打包成官方 `<student_id>.zip` 並通過 `check_submission.py` 的固定流程。

缺少這些，Round 1 的研究問題（RQ0–RQ4）無法以可信、可重現的方式回答，最終提交也有重現失敗的風險。

## Solution

建立一套**最小可行**的 research infrastructure，剛好足以執行 Round 1 計畫的 M0–M5，並從第一天就以最終提交格式為目標：

1. **訓練核心程式住在 `training/`**（即將提交的資料夾），以 CLI／函式形式提供「下載 → 驗證 → 前處理 → SFT → 匯出 PEFT adapter」；`download.sh` 只從公開來源（HF）抓資料與模型。
2. **Colab notebook 只是薄殼**：clone／`pip install` repo（不上傳大型程式包）、設定參數、呼叫 `training/` 或評估 CLI、把輸出寫到 Google Drive。相同的程式碼路徑同時服務實驗與最終重現。
3. **評估沿用 TA 的 `run_economy.py`**，只在本地 config 副本上改量測用設定（`market_count: max`、`save_trajectories: true`、item list、rotate）；由一個 experiment config 描述「哪些變體（LoRA × persona）以多少複本入場」，並自動生成 agents 目錄與 economy config。
4. **Trajectory Analyzer 在本機 CPU 執行**，讀取 run 目錄，輸出逐 turn 表、每 agent-market 指標、成對差與 bootstrap CI、失敗分類與代表性片段。
5. **每次 run 都寫一份 manifest**（config、git commit、雜湊值、seed、硬體、耗時），結果匯出成固定 schema 的 CSV／JSON，可直接更新 EXPERIMENT_TRACKER 與 Research Wiki。
6. **Submission builder** 從 repo 組出官方 zip，並以官方 `check_submission.py` 驗證。

不導入任何未核准的進階訓練技術：本輪只有「官方資料、格式轉換、固定超參數的 LoRA SFT」。

---

## User Stories

### Dataset Loading & Validation
1. As a researcher, I want one command that downloads `miulab/ADL26W-final-train` from the public HF hub into a fixed local/Drive cache, so that every notebook and the final `download.sh` use the identical data source without credentials.
2. As a researcher, I want the download to pin a dataset revision (commit hash) and record it, so that a later dataset update cannot silently change my training data.
3. As a researcher, I want each record validated against an expected schema (`id, role, tools, messages, outcome{...}`), so that malformed records are reported rather than crashing training.
4. As a researcher, I want a validation report listing counts per role (expect ≈1,208 seller / ≈1,091 buyer), invalid records and their reasons, so that I can confirm the data matches what was sampled in Problem Analysis.
5. As a researcher, I want the audit to compute the token-length distribution after applying the Qwen3.5 chat template (P50/P95/max per role), so that max_len for SFT is decided from evidence (plan §6.3).
6. As a researcher, I want the audit to check whether assistant tool calls match the `qwen3_coder` XML format expected at inference, so that I know whether a format conversion is needed (M0 gate).
7. As a researcher, I want the audit to detect whether system prompts contain old rules, personas or thinking content, so that I understand what the SFT data will teach.
8. As a researcher, I want the audit to report outcome distributions (deal rate, profit/price) per role, so that I can describe the data in the report.
9. As a researcher, I want the audit to determine whether `id` reveals episode grouping, so that the train/val split can be grouped by episode and avoid leakage.
10. As a researcher, I want the audit to run on CPU (local or Colab CPU runtime), so that M0 costs zero GPU.

### Data Preprocessing
11. As a researcher, I want records split by role into separate seller and buyer datasets, so that each LoRA trains only on its own role.
12. As a researcher, I want a deterministic 95/5 train/val split (seeded, episode-grouped when possible), so that val-loss is a stable sanity signal and not a model-selection tool.
13. As a researcher, I want tool calls converted to the inference-time `qwen3_coder` format only when the audit shows a mismatch, with the conversion logged, so that B2 differs from B0 only by "official data", not by hidden strategy filtering.
14. As a researcher, I want no strategy-level filtering or rewriting of trajectories in this round, so that RQ2 measures the net effect of the official data as-is.
15. As a researcher, I want over-long examples truncated from the front at the nearest turn boundary (keeping system prompt + most recent turns) up to max_len, so that long trajectories still fit in memory and resemble the 6-turn inference window.
16. As a researcher, I want loss masks that cover only assistant tokens, so that the model learns actions, not observations.
17. As a researcher, I want preprocessing to emit statistics (examples kept/truncated/dropped, tokens per example), so that I can report exactly what was trained on.
18. As a researcher, I want preprocessing outputs content-hashed, so that a training run can be traced back to the exact prepared data.

### Buyer / Seller SFT Pipeline
19. As a researcher, I want a single SFT entry point parameterized by role (seller|buyer) and mode (smoke|full), so that both LoRAs come from the same reproducible code path.
20. As a researcher, I want the fixed hyperparameters of plan §6.3 (r=16, α=32, dropout 0.05, attn+MLP of the language model only, lr 1e-4, cosine, warmup 3%, 1 epoch, ≈32k-token effective batch, seed 0) stored in a config file, so that no hyperparameter search happens implicitly.
21. As a researcher, I want the trainer to refuse configs that violate submission rules (rank > 32, DoRA, vision/embedding/lm_head targets), so that I never train an unsubmittable adapter.
22. As a researcher, I want a smoke mode (64 seller trajectories, 30 steps) that reports peak GPU memory and tokens/s, so that M1b calibrates cost before full training.
23. As a researcher, I want the pipeline to use a memory-safe cross-entropy path (fused/chunked, assistant-only) and to report whether linear-attention kernels are active, so that the known logits-memory and slow-fallback risks are detected early.
24. As a researcher, I want val-loss logged at fixed intervals and written to the run directory, so that I can confirm training is sane (gate: not diverging) without using it to pick models.
25. As a researcher, I want training to be resumable from the last saved step after a Colab disconnect, so that a lost session does not cost a full rerun.
26. As a researcher, I want the trainer to be deterministic given the seed and data hash to the extent the hardware allows, so that the TA can reproduce it.

### LoRA Checkpoint Management
27. As a researcher, I want the final adapter saved as PEFT `adapter_config.json` + `adapter_model.safetensors` only, so that it matches the submission format directly.
28. As a researcher, I want a post-save check that verifies rank, target modules, base model name and weight key names (`model.layers.*` or `model.language_model.layers.*`), so that format errors are caught before evaluation.
29. As a researcher, I want a load test that serves the adapter in vLLM and confirms its output differs from the base model on a fixed prompt and that tool calls parse, so that I know the adapter actually takes effect (M1b gate).
30. As a researcher, I want every checkpoint to carry a metadata file (role, data hash, config hash, git commit, steps, val-loss, hardware, wall time) stored beside but not inside the submittable folder, so that provenance is never lost.
31. As a researcher, I want each checkpoint identified by a content hash of its safetensors, so that experiment records refer to exact weights.
32. As a researcher, I want intermediate checkpoints kept only on Drive and excluded from the repo and the zip, so that the submission stays within the rules.
33. As a researcher, I want the identity adapter of `example_student` registered as the "Raw" model for B0/B1, so that raw and SFT variants are loaded through the same LoRA path.

### Colab Training Notebooks
34. As a researcher, I want a CPU data-audit notebook that runs the dataset validation and audit, so that M0 is reproducible in Colab without GPU.
35. As a researcher, I want an SFT notebook that installs the repo from git at a pinned commit, mounts Drive, runs `download.sh`, and calls the `training/` entry point with role and mode parameters, so that formal training never relies on uploaded code bundles.
36. As a researcher, I want an evaluation notebook that installs the repo, downloads TA LoRAs, generates the agents directory and economy config from an experiment config, launches vLLM, runs `run_economy`, and writes the run directory to Drive, so that M1a/M4 can run end-to-end.
37. As a researcher, I want evaluation and training notebooks to be separate runtimes, so that vLLM and training never compete for GPU memory.
38. As a researcher, I want every notebook to print and save its environment (GPU type, driver, package versions, git commit), so that results are traceable to hardware.
39. As a researcher, I want notebooks to support `--resume RUN_DIR` for evaluation and checkpoint resume for training, so that disconnects are recoverable.
40. As a researcher, I want notebooks to contain no logic beyond parameters, installation and calls, so that the training logic lives only in `training/` and is identical for reproduction.
41. As a researcher, I want each notebook to report elapsed GPU time at the end, so that cumulative GPU-h can be checked against the round budget.

### Marketplace Evaluation Pipeline
42. As a researcher, I want an experiment config that lists variants (LoRA ref × persona file × replica count) per role, phase, item list and rotate flag, so that the B0–B3 matrix is declared, not hand-assembled.
43. As a researcher, I want the pipeline to materialize agent folders (one per variant replica, persona copied 1·1·1) and a local economy-config copy from that declaration, so that the TA config files stay untouched.
44. As a researcher, I want a mandatory `--mock-llm --dry-run` check before any GPU run that confirms seating (P1: 12 students + 3 TA = 3 markets; P2: 12 + 3 = 2 markets), so that wrong designs are caught at zero cost.
45. As a researcher, I want all four variants to sit in the same markets against the released TA agents (thinking on), so that comparisons are paired.
46. As a researcher, I want Dev item lists E1 (public), E2, E3 (seeds 101, 102) and Holdout H1–H3 (seeds 901–903) generated by a seeded CPU generator following ITEMS.md, so that the three-tier evaluation (D4) is reproducible.
47. As a researcher, I want the generator to validate its output statistics against the public item file (kind counts 5/5/5/5/4, 6 low-grade items, cost/value ratio ranges), so that generated economies are faithful.
48. As a researcher, I want Holdout files hashed into the tracker and blocked from use by default (an explicit flag required), so that holdout cannot leak into model selection.
49. As a researcher, I want scripted opponents (`policies.py`) available as an optional robustness mode, so that M5 spot checks reuse the same pipeline.
50. As a researcher, I want thinking off for all four groups enforced by the generated `agent.yaml`, so that it stays a fixed control variable.

### Trajectory Analyzer
51. As a researcher, I want the analyzer to read a run directory produced by `run_economy` (real or mock) and build a per-turn table (fields of plan §7.1), so that every action is inspectable.
52. As a researcher, I want the analyzer to map each agent back to its variant, replica, persona hash and LoRA hash via the run manifest, so that metrics aggregate by B0–B3.
53. As a researcher, I want per agent-market derived metrics for seller and buyer (plan §7.2: outcome, format, action economy, pricing, buyer-specific duplicate purchases, quality, negotiation, memory), so that failures are quantified.
54. As a researcher, I want rule-based failure labels F1–F4 and F6 computed automatically, so that the failure distribution is objective.
55. As a researcher, I want a sampling helper that picks 10 agent-markets per group for manual F5/F7 labelling and stores the labels in a file, so that manual annotation is reproducible.
56. As a researcher, I want 3 representative transcript excerpts per failure class exported, so that the report and persona v1 cite concrete evidence.
57. As a researcher, I want the analyzer to run on local CPU in minutes, so that analysis does not consume GPU budget.
58. As a researcher, I want the analyzer to produce identical output given the same run directory, so that analysis is reproducible.

### Experiment Configuration
59. As a researcher, I want one config file per experiment run (Run ID from the tracker, milestone, variants, phase, split, item list, rotate, seed, budget cap), so that each tracker row maps to exactly one config.
60. As a researcher, I want configs to require Hypothesis, Baseline, Variables, Metrics, Compute Budget and Success Criteria fields, so that AGENTS.md #4 is enforced at launch time.
61. As a researcher, I want the pipeline to refuse to start when the declared budget would exceed the remaining round budget, so that no unbounded iteration happens (AGENTS.md #6).
62. As a researcher, I want frozen artifacts (Strategy persona v1, Default persona, holdout files) referenced by hash, and a hash mismatch to abort the run, so that frozen inputs cannot drift.

### Metrics & Result Export
63. As a researcher, I want anchor scores computed with the official formula (TA P10→0.15, P80→0.85, uncapped, per economy, averaged), so that local numbers are comparable to grading.
64. As a researcher, I want the relative-to-TA raw difference reported alongside, so that noise from only 3 TA anchors is reduced.
65. As a researcher, I want paired differences (B1−B0, B2−B0, interaction) with market-level block bootstrap 95% CIs, so that RQ1–RQ3 are answered with the pre-registered decision rule (|Δ| ≥ 0.10 and CI excludes 0, direction reported).
66. As a researcher, I want the best-of-replicas score reported but flagged as upward-biased, so that it is never mistaken for the primary metric.
67. As a researcher, I want the per-agent-market SD and an estimate of how many economies are needed to detect 0.10, so that the M1 → M2 sample-size gate is computed, not guessed.
68. As a researcher, I want results exported to fixed-schema CSV/JSON plus a markdown summary, so that tracker rows and Research Wiki entries can be updated directly.
69. As a researcher, I want each summary to separate verified facts, possible explanations and open questions, so that AGENTS.md #7 is followed.

### Reproducibility
70. As a researcher, I want every run (training or evaluation) to write a manifest with git commit, dirty flag, config hash, data hash, persona/LoRA hashes, item-list hash, seeds, package versions, GPU type and wall time, so that any number can be traced.
71. As a researcher, I want `training/download.sh` to fetch everything not in the zip (dataset at pinned revision, base model) from public sources without credentials, so that reproduction never needs private tokens.
72. As a TA reproducing my work, I want a documented command sequence (`bash download.sh`, then the train command per role) that rebuilds both LoRAs and writes them to known paths, so that I can verify the submission.
73. As a researcher, I want a reproduction check that reruns smoke training from a clean clone and compares data hash, config hash and val-loss trajectory, so that broken reproduction is detected before the deadline.
74. As a researcher, I want the `training/README.md` template answered from the manifests (environment, hardware, time, data, commands, checkpoint mapping, thinking off), so that the README is accurate and the checker does not reject it.

### 官方 Submission Format
75. As a student, I want a builder that copies `training/` and `agents/<student_id>/{seller,buyer}` into `handin/<student_id>/` and zips it excluding caches and non-adapter weights, so that the zip follows `docs/SUBMISSION.md`.
76. As a student, I want the builder to run the official `check_submission.py` on the zip and fail on any error, so that I never hand in an invalid package.
77. As a student, I want the builder to verify persona files ≤ 8,000 characters, the first three present, and `agent.yaml` only setting `reasoning`, so that persona rules are respected.
78. As a student, I want the builder to confirm the submitted adapters' hashes match the checkpoints recorded in the final experiment manifest, so that I submit exactly what I evaluated.
79. As a student, I want the builder to refuse to include TA LoRA weights or any derivative, so that the "no TA LoRA" rule is never broken.
80. As a student, I want a dry-run of the builder usable early (with the identity adapter), so that the submission path is proven long before the 2026-12-20 deadline.

---

## Implementation Decisions

### 模組劃分（新程式碼不碰 `adlmarket/`）
- **TA 引擎不可修改**：`adlmarket/`、`run_economy.py`、`run_market.py`、`configs/*.yaml`、`scripts/check_submission.py` 只被呼叫或複製設定副本，永不就地修改。評分使用 TA 版本，任何依賴修改引擎的行為都無效。
- **`training/`（提交範圍）**：只放重現 LoRA 所需的程式——資料下載／驗證／前處理、SFT、adapter 匯出與格式檢查、`download.sh`、訓練 config、README。不放評估或分析程式（避免提交物膨脹；README 可以說明評估在 repo 他處）。
- **研究工具套件（不提交）**：一個獨立於 `adlmarket` 的本地套件，包含 experiment config 載入、agents／economy config 生成、item-list 生成器、run manifest、Trajectory Analyzer、指標與匯出、submission builder。
- **Notebooks（`notebooks/`）**：`00_data_audit`（CPU）、`01_eval_market`（GPU）、`02_sft`（GPU）。只含參數、安裝、呼叫與 Drive I/O。

### 深模組與介面（概念層級）
- **Dataset module**：`load(role, revision) → records`；`validate(records) → ValidationReport`；`audit(records, tokenizer) → AuditReport`；`prepare(records, role, cfg) → PreparedDataset + PrepStats + data_hash`。前處理只做：role 切分、episode-grouped 95/5 split、必要時的 tool-call 格式轉換、從前端依 turn 邊界截斷、assistant-only loss mask。**禁止策略過濾**。
- **SFT module**：`train(role, mode, cfg_path) → CheckpointDir`。讀固定 config；違反提交規則（rank>32、DoRA、非 LM 層 target）直接拒絕。smoke 模式＝64 條、30 step。必須使用 fused／chunked CE；啟動時回報 linear-attention kernel 是否啟用。支援從最近 step resume。
- **Checkpoint module**：`verify_adapter(dir) → report`（rank、target、base model、key 命名）；`load_test(dir) → {differs_from_base, tool_call_parses}`（透過 vLLM，與評估同版本 0.25.1）；metadata 檔與 safetensors content hash 存在 checkpoint 旁（Drive），提交目錄只含兩個檔案。
- **Experiment config**：YAML，一個 Run ID 一份。必填欄位：`run_id, milestone, hypothesis, baseline, variables, metrics, compute_budget_gpu_h, success_criteria, role, phase, item_list, rotate, seed, variants[]`；variant = `{name: B0..B3, lora_ref, persona_ref, replicas}`。`lora_ref`／`persona_ref` 以 hash 釘住；凍結物 hash 不符即中止。Holdout item list 需要明確 opt-in 旗標。
- **Market materializer**：從 experiment config 產生 agents 目錄（每個 replica 一個資料夾、persona 1·1·1、`agent.yaml` 固定 `reasoning: false`）與本地 economy config 副本（`market_count: max`、`save_trajectories: true`、item list、rotate）。先強制跑 `--mock-llm --dry-run` 並比對預期座位（P1：3 市場、P2：2 市場）。
- **Item-list generator**：`generate(seed, catalog) → items.json`，依 ITEMS.md：cost = list × U(0.5,0.7)、value = list × U(1.2,2.0)、kind 5/5/5/5/4、6 個低品級；附統計驗證。E2/E3 = seed 101/102；H1–H3 = seed 901–903，生成後 hash 寫入 tracker 即凍結。
- **Run manifest**：所有 training／evaluation run 都寫一份 JSON：git commit + dirty flag、config hash、data hash、persona／LoRA／item-list hash、seeds、package versions、GPU 型號、wall time、GPU-h。也是 GPU 預算累計的唯一來源。
- **Trajectory Analyzer**：`analyze(run_dir, manifest) → AnalysisBundle`；輸入為 `transcript.jsonl`、`events.jsonl`、`inference.jsonl`、`scores.jsonl`、`economy_stats.json`、`agents.jsonl`。輸出：逐 turn 表（plan §7.1）、每 agent-market 指標（§7.2）、F1–F4、F6 自動標記、F5/F7 抽樣清單與人工標註檔、每類 3 個片段。純 CPU、決定性（抽樣以 seed 固定）。
- **Metrics & export**：錨點分數沿用官方公式（P10→0.15、P80→0.85、`floor(p/100×(n−1))`、不設上限、每 economy 一次再平均）；相對 TA 差；以 (economy, market) 為重抽單位的 block bootstrap 95% CI；事前登記的判定規則（|Δ| ≥ 0.10 且 CI 不含 0，附方向；否則「無法區分」）；best-of-replicas 標示為偏誤參考；SD 與所需 economy 數估計。匯出固定 schema 的 CSV／JSON 與 markdown 摘要（facts／explanations／open questions 三段）。
- **Submission builder**：從 repo 組 `handin/<student_id>/`，排除快取與非 adapter 權重，拒絕任何 TA LoRA 衍生物；檢查 persona ≤ 8,000 字元與 `agent.yaml` 只含 `reasoning`；比對 adapter hash 與最終 manifest；最後執行官方 `check_submission.py`，失敗即中止。

### 架構決策
- **單一程式路徑**：Colab notebook 與最終重現呼叫同一個 `training/` entry point；notebook 不得包含訓練邏輯。
- **安裝方式**：notebook 以 `git clone` 指定 commit + `pip install -e .` 取得程式；資料與模型由 `download.sh`／HF 下載；不上傳程式包。
- **儲存**：大型產物（checkpoint、run 目錄、HF cache）放 Google Drive；repo 只存 config、manifest、匯出表與小型摘要。
- **兩個 runtime**：評估（vLLM）與訓練分開 Colab runtime。
- **Raw 模型**：B0／B1 使用 `example_student` 的 identity adapter，與 SFT 變體走同一 LoRA 載入路徑（研究對照，最終不提交）。
- **四組同場**：B0–B3 同一次 `run_economy`、同一批市場，成對比較；M5 對勝出組做單變體確認。
- **Thinking**：本輪全部 off，由 materializer 強制。
- **預算**：round 上限 25 GPU-h（plan 建議值）；啟動前檢查剩餘預算，超出即拒絕並回報。

### 對齊的已確認決策
- D1：主要成功標準為 P1/P2 穩健度 → 指標以錨點分數與相對 TA 差為主，P3 不在本輪範圍。
- D2：persona 投資組合 → 本輪不做（每組單一 persona 檔案 × 3 複本），基礎設施需能在下一輪支援 3 個不同 persona。
- D3：欺騙／低品級 → 本輪只量測（F5、F6 分類與品質指標），不做攻擊策略。
- D4：Dev／Holdout／代理錨點三層 → 由 item-list generator、holdout 鎖與錨點公式實作。

---

## Testing Decisions

**好測試的定義**：只測外部行為（給定輸入檔 → 輸出檔／報告／退出碼），不測內部函式拆法；以固定 fixture 和 seed 達成決定性；全部可在本機 CPU 上執行，不需 GPU、不需網路（下載以本地 fixture 取代）。

**測試 seam（由高到低，盡量少）**
1. **Run directory seam（主要）**：以 `run_economy.py --mock-llm` 在 CPU 上產生真實格式的 run 目錄，作為 materializer → evaluation → analyzer → metrics/export 整條鏈的整合測試輸入。驗證：dry-run 座位符合設計、analyzer 輸出表齊全、錨點分數與手算一致、bootstrap 在固定 seed 下可重現、失敗標記在人工構造的情境（重複購買、高於價值買進、低於成本賣出、no_call）被正確觸發。
2. **Dataset fixture seam**：一小份手工挑選的官方格式記錄（含故意壞掉的記錄、超長記錄、非 `qwen3_coder` 格式的 tool call）→ validate／audit／prepare 的報告、split 決定性、截斷在 turn 邊界、loss mask 只覆蓋 assistant token、data hash 穩定。
3. **Submission seam**：以 identity adapter 組出 zip，交給官方 `check_submission.py`；另造違規案例（persona 超長、rank 64、含 TA 權重、`agent.yaml` 多欄位）確認 builder 拒絕。
4. **Generator seam**：固定 seed 產生的 item list 與統計驗證（kind 數量、低品級數、比例範圍）；holdout 未 opt-in 時拒絕使用。

**不在本機測試、改以 GPU gate 驗證**：SFT 實際訓練與 vLLM 載入（M1b smoke：記憶體峰值、tok/s、adapter 生效、tool call 可解析）。這些在 notebook 中以斷言形式呈現，失敗即停（plan §5 Gate）。

**Prior art**：repo 目前沒有測試套件；可參考 `run_economy.py --mock-llm`／`--dry-run` 作為零 GPU 的驗證手段，以及 `scripts/check_submission.py` 作為格式驗證的權威來源。

---

## Out of Scope

- 任何未核准的進階訓練技術：RL／DPO／rejection sampling、自產軌跡（T4.2／T4.3）、資料策略過濾或重新格式化（T4.1）、負樣本（T4.4）、persona-conditioned SFT、teacher 蒸餾、超參數搜尋。
- Thinking on 的訓練或評估。
- Persona 投資組合（D2）的實際撰寫；Strategy persona v1 的內容（屬 M2 研究工作，不是基礎設施）。
- Holdout（H1–H3）評估執行（只生成並凍結）。
- 付費強化對手或付費 API。
- P3（學生間）模擬與排名預測。
- 修改 TA 引擎、規則、評分或 config 預設值。
- Report（PDF）撰寫，以及 Research Wiki 內容本身（只提供可直接貼入的匯出）。
- 視覺化儀表板（既有 `docs/visualizer.html` 已足夠檢視 transcript）。

## Further Notes

- **待使用者最終確認**：`EXPERIMENT_PLAN.md` §10 的四項（25 GPU-h 上限與 A100；identity adapter 代表 raw；四組同場；本輪不碰 Holdout）在文件中仍標示未勾選。本規格依使用者「已確認」的表述採用這四項的建議值；若有變更，只影響 experiment config 的預設與預算檢查，不影響模組劃分。
- **Grilling decisions 的來源**：repo 內沒有獨立的 grilling 記錄檔；本規格以 PROBLEM_ANALYSIS §8 的 D1–D4（標記 [決策]）為已確認決策。若 grilling 另有結論未寫入文件，建議補記到 `docs/adr/` 或 PROBLEM_ANALYSIS §8。
- **最大風險**：(1) 官方資料 tool-call 格式與 `qwen3_coder` 不符；(2) logits 記憶體（vocab ≈ 248k）與 linear-attention kernel；(3) Colab 斷線。前兩者由 M0 audit 與 M1b smoke gate 揭露，第三者由 Drive 儲存 + resume 處理。
- **時程**：Code 截止 2026-12-20。Submission builder 應在第一週以 identity adapter 跑通，確保提交路徑不是最後才驗證。
- 規格與程式不一致處（預算 $514 vs $516.81、`exceeds_need` 不會觸發等）以程式為準，見 PROBLEM_ANALYSIS §9。
