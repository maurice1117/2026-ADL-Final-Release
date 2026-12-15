# L1 記憶體工程 E0 報告（CPU-only，2026-12-13）

前置研究：`refine-logs/L1_MEMORY_ENGINEERING_RESEARCH.md`。

使用者 2026-12-13 批准 E0，要求如下：
- 工程目標是在固定的 22 GiB PyTorch 記憶體預算下穩定運作；採 Minimum Sufficient Optimization：一種方案夠用就不再疊加。
- 實作優先順序：Activation Offloading → Sequence-tiled MLP → 可設定的 per-process 上限；巢狀 checkpoint 列為備援，這一輪不實作。
- 不使用 GPU，不執行 R082c／R083，不改 `lab_caps.yaml`，不改研究設計。

本報告依使用者要求的六項依序交付：
1. 實作報告（§1）
2. 數值一致性測試報告（§2）
3. 完整 pytest 結果（§3）
4. E1 計畫與 GPU 預算（§4）
5. 各技術的位置、原理、取捨與限制（§5）
6. Engineering Learning Notes（§6）

---

## 1. 實作報告

### 1.1 新增與修改的檔案

| 檔案 | 內容 |
|---|---|
| `training/sft/memory.py`（新） | 三個技術的實作與 `describe()`；torch 延遲 import |
| `training/sft/config.py` | `SFTConfig` 新增 4 個欄位；`validate` 新增檢查；預設值不寫入 `to_dict()`，所以 baseline 的 config hash 不變 |
| `training/sft/train.py` | 啟動時套用上限；載入 LoRA 後套用 tiling；backbone forward 包在 `backbone_context`；有 offload 時每步 log 記錄搬運量 |
| `training/sft/gate2_l1.py` | `_Ctx` 同樣接上三個開關；`hf1.json` 與 G3 只**額外記錄** `memory`、`offload`、`alloc_retries`、`num_ooms`，**G3 判定邏輯與門檻不變** |
| `training/tests/test_memory_options.py`（新） | 17 個測試：config、上限、offload、tiling |

### 1.2 設定開關（全部預設關閉）

| 欄位 | 預設 | 意義 | 檢查 |
|---|---|---|---|
| `offload_activations` | `false` | checkpoint 邊界放到 host 記憶體，backward 時再搬回 | 開啟時必須同時開 `gradient_checkpointing`，否則會搬運所有中間張量 |
| `offload_pin` | `"auto"` | host 記憶體種類：`auto`（先試 pinned，失敗改 pageable）／`on`（只用 pinned，失敗就報錯）／`off`（只用 pageable） | 值必須是三者之一 |
| `mlp_tile` | `0` | MLP 沿序列切段的長度（token），0 = 關閉 | 整數且 ≥ 0 |
| `mem_cap_gib` | `0.0` | 每個 process 的 caching allocator 上限（GiB），0 = 關閉 | 數字且 ≥ 0 |

- 沒有改動任何一個既有的訓練設定：dtype（bf16）、LoRA rank 16／alpha 32／dropout 0.05、target regex、訓練資料、max_len 28,672、loss（只對 target 位置算分塊 CE）、optimizer（AdamW lr 1e-4）、schedule、梯度裁剪、seed 都不變。
- `configs/sft_l1.json` 沒有改；開關要等 E1 決定之後才會寫進設定。
- **baseline 不變**：`sft_l1.json`、`sft_round1.json` 和 R083 RunSpec 的 config hash，和 E0 之前（git `9b99e1f`）完全相同，已寫成測試。開關開啟時才會寫進 hash，所以不同開關的 checkpoint 不能互相 resume，這是刻意的保守設計。

### 1.3 相容性審查（實際安裝版本）

實驗室版本：torch 2.11.0、transformers 5.22.1、peft 0.21.2、fla 0.6.1、causal-conv1d 1.7.0。本機測試用同樣的 torch、transformers、peft 版本（Python 3.12）。

| 對象 | 審查結果 | 依據 |
|---|---|---|
| torch 2.11 non-reentrant checkpoint | 每個 checkpoint 區段的輸入，是由 `_NoopSaveInputs` 在區段的 hook **之外**用 `save_for_backward` 存的，所以外層的 `saved_tensors_hooks` 攔得到；區段內部存的張量則被 checkpoint 自己的 hook 處理，外層看不到。所以外層 offload 只會搬「邊界」。 | 讀 `torch/utils/checkpoint.py` 原始碼；`test_offload_moves_only_layer_inputs_and_frees_them` |
| transformers 5.22.1 `GradientCheckpointingLayer` | `hidden_states` 以位置參數傳入 checkpoint，所以會經過 `save_for_backward`。`position_embeddings` 等 kwargs 被綁在 `partial` 裡，由閉包持有，不經過 hook；它們很小，而且 32 層共用。 | 讀原始碼；同一個測試 |
| `enable_input_require_grads` | 第 0 層的輸入（embedding 輸出）會被設成需要梯度的 **leaf**，由 autograd 的 AccumulateGrad 直接持有，offload 搬不走。**這一份會留在 GPU**，L = 27.5k 時約 0.13 GiB。 | 測試第一次執行時發現（§2.3） |
| peft 0.21.2 LoRA | LoRA 權重是 fp32，每個 LoRA module 會把輸入轉成 fp32（研究報告 §1.4）。tiling 只是讓這些副本變成一段一段的大小，數值不變。dropout 是每段各自呼叫。 | 測試 |
| fla 0.6.1 / causal-conv1d | 兩個開關都不碰 linear attention 的 kernel：fla 存的張量都在 checkpoint 區段內，不會被 offload；tiling 只包 MLP。**CPU 上沒有 fla**，用的是 torch fallback，所以和 fla 搭配的情況只在原始碼層面確認過，E1 要在 GPU 上驗證。 | 原始碼審查 |
| 分塊 CE（`chunked_ce_sum`） | **刻意不放進 offload 範圍**：它的 checkpoint 會存 lm_head 權重（248,320 × 2,560 bf16 ≈ 1.18 GiB），放進去的話每個分塊都會複製一次權重。 | 設計 |

---

## 2. 數值一致性測試報告

### 2.1 測試設定

- **模型：** 從 Qwen3.5-4B 的真實 text config 縮成 4 層（3 層 linear attention + 1 層 full attention，順序和真模型一樣），寬度縮小（hidden 128、MLP 320），隨機權重，**float32**。
- **訓練設定：** 照 train.py：gradient checkpointing 開啟（non-reentrant）、`enable_input_require_grads`、LoRA 用 L1 的固定 regex（r 16、alpha 32）。
- **訓練流程：** 照 train.py：
  - 每步 2 筆樣本，一筆一筆 backward；
  - CE 只算最後 12 個 target token 的分塊 CE；
  - `clip_grad_norm(1.0)` 之後 AdamW（lr 1e-4）；
  - 共 3 步，每筆 100 token（tiling 用 32 token 一段，最後一段較短）。
- **初始值：** LoRA B 初始為 0 時，A 第一步的梯度恆為 0，所以測試把 B 初始化成小亂數（std 0.02），讓每條路徑都有梯度。
- **seed：** 模型 seed 0、資料 seed 2、dropout RNG seed 123，每次執行都相同。

### 2.2 事先登記的容差（寫在 `test_memory_options.py` 開頭，第一次執行前就定好，之後沒有放寬）

| 對象 | 容差 | 理由 |
|---|---|---|
| offload、上限 | **完全相同**（`torch.equal`） | 只改變存放位置或 allocator 上限，任何差異都是 bug |
| tiling，dropout = 0，和不分段比 | forward hidden、loss、LoRA 梯度、AdamW m／v 的相對 L2 誤差 ≤ **1e-5**；參數更新量（θ_k − θ_0）≤ **1e-4** | 只有 GEMM 的分塊方式不同，fp32 的捨入差約 1e-7；Adam 除以 √v，會放大接近 0 的座標的差異，所以更新量多給一個數量級 |
| tiling，dropout = 0.05 | 和「同樣分段、用一般 autograd、不重算」的參考實作比，容差同上 | 驗證 backward 重算時重現了 forward 的 dropout 遮罩 |
| 凍結參數 | 每次執行都和初始值**完全相同** | 不應更新的參數不能被動到 |

### 2.3 結果（實測數值，`e0_metrics.py`，本機 CPU）

| 比較 | hidden | loss | LoRA 梯度 | Adam m | Adam v | 參數更新 | 凍結參數 | RNG 狀態 |
|---|---|---|---|---|---|---|---|---|
| offload vs baseline（dropout 0.05） | 0 | 0 | 0 | 0 | 0 | 0 | 不變 | 相同 |
| offload vs baseline（dropout 0） | 完全相同（測試） | | | | | | 不變 | 相同 |
| tiling vs baseline（dropout 0） | 3.9e-7 | 9.1e-8 | 4.2e-7 | 6.9e-7 | 6.9e-7 | 5.1e-6 | 不變 | 相同 |
| tiling vs 分段參考（dropout 0.05） | 3.5e-7 | 4.1e-8 | 5.7e-8 | 6.1e-7 | 6.7e-7 | 2.0e-6 | 不變 | 相同 |
| tiling vs baseline（dropout 0.05，**預期會不同**） | 0.18 | 1.8e-3 | 0.38 | 0.38 | 0.33 | 0.56 | 不變 | 相同 |

訓練參數名單：每個比較中兩邊都是同樣 50 個 LoRA tensor（4 層的縮小模型）。

記憶體行為（測試 assert）：

| 測試 | 結果 |
|---|---|
| offload 是否只搬邊界 | 4 層的模型 forward 結束後，baseline 有 4 個層輸入活著；offload 時只剩第 0 層（embedding 輸出的 leaf，見 §1.3）。搬走的張量數在 n 到 n+4 之間 |
| pinned 失敗的 fallback | 模擬 pinned 配置失敗：`auto` 只失敗一次，之後全部改用 pageable，結果完全相同；`on` 直接報錯 |
| tiling 存了什麼 | 一層 MLP 為 backward 存的位元組：不分段 1,441,536 B；分段後 **51,200 B（剛好等於輸入 x 的大小）**，約 1/28 |
| tiling 會不會保存所有分段 | backward 時同時存在的分段計算圖最多 **1 個**，結束後歸 0，所以 autograd 沒有保存所有分段 |
| eval（no_grad）路徑 | 分段與不分段相對誤差 ≤ 1e-5 |

### 2.4 怎麼解讀

- **offload：** 在 fp32、dropout 開啟的情況下，forward、loss、梯度、Adam 狀態、多步更新、RNG 全部逐位元相同，凍結參數沒動。
- **tiling：** dropout = 0 時誤差 ≤ 5.1e-6，在容差內；backward 也重現了 forward 的 dropout 遮罩。**但是 L1 用 `lora_dropout = 0.05`，分段後遮罩是逐段產生的，和 baseline 的遮罩不同。** 在 LoRA B 不為 0 的測試模型上，3 步之後參數更新相差 56%。這和換一個 dropout seed 的效果同一性質：統計上相同，但訓練軌跡不同。所以 tiling **不是逐位元等價**，R083 用 tiling 時不能和「不分段」逐位元比對。
- **CPU 不等於 GPU：** 這些結果是 fp32、CPU、torch fallback 下得到的。GPU 上是 bf16、cuBLAS、fla kernel、CUDA philox RNG，backward 可能有不確定性（atomic 加法），所以不能直接當作 GPU 一致性的證據。E1 要在 3090 上重新比對（§4）。

---

## 3. 完整 pytest 結果（2026-12-13）

| 範圍 | 環境 | 結果 |
|---|---|---|
| `training/tests`（含新增 17 個） | Python 3.12、torch 2.11.0+cpu、transformers 5.22.1、peft 0.21.2（和實驗室相同版本） | **117 passed** |
| `tests` | `uv run --no-project --with pyyaml --with pydantic --with openai --with pytest` | **443 passed** |

---

## 4. E1 計畫（只提出，不執行；需要另外批准）

### 4.1 需要先做的準備（CPU，0 GPU-h，也需要批准）

新增 `training/sft/mem_probe.py`，在**同一個 process** 中依序量測多種設定，只需要載入一次模型：
- 每種設定跑 train 最長的 3 筆樣本（27,272／27,138／27,128 token），做 forward + backward，不做 optimizer step。不量 val，因為 R083 對 val 只做 forward。
- 每種設定之間先 `empty_cache`，再 `reset_peak_memory_stats`。tiling 可以在執行中途套用；上限可以在執行中途調整。
- 記錄：peak allocated／reserved、OOM、每筆秒數與 tok/s、`num_alloc_retries`、offload 的搬運量與 pinned／pageable 比例。
- baseline 開啟 `torch.cuda.memory._record_memory_history`。baseline 可能 OOM，因為 Sysmem Fallback 已關，而預估 reserved 約 22.85 GiB，高於可用的 22.70 GiB；**OOM 時一樣存下 snapshot**，因為 OOM 當下的 snapshot 正好就是峰值位置。
- 加上 CPU 測試（假 torch 或 CPU 小模型）之後才上 GPU。

### 4.2 依序量測（sequential；達標就停，規則事先登記）

| 步驟 | 設定 | 預估時間 |
|---|---|---|
| 0 | 載入模型、建立 LoRA | 約 2 min |
| 1 | **Baseline profiling**：無開關、無上限，存 snapshot；另外把第 1 筆重跑一次，量 GPU 本身的不確定性（noise floor） | 約 2.5 min |
| 2 | **Offload**（`offload_pin=auto`）＋上限 22 GiB | 約 1.5–2.5 min |
| 3 | 只在步驟 2 未達標時：**tiled MLP**（`mlp_tile=4096`）＋上限 22 GiB | 約 1.5 min |
| 4 | 只在 2、3 都未達標時：回報，不自動嘗試組合或巢狀 checkpoint | — |

**合計 ≤ 9 min ≈ 0.15 GPU-h**（目標值；步驟 3 沒跑時約 0.1 GPU-h）。

### 4.3 判定標準（事先登記；G3 不變）

1. **記憶體：** 3 筆的 peak reserved 都 ≤ **22.0 GiB**，且沒有 OOM。≤ 21.0 GiB 是理想值，只記錄、不作為門檻。
2. **吞吐：** 該設定 3 筆的 tok/s 中位數 ≥ **0.85 × 同一次 probe 的 baseline**。baseline OOM 的話，改用 0.85 × R082b G6 的 1,402 tok/s，也就是 1,192 tok/s。
3. **GPU 數值一致性**（第 1 筆樣本，同一個 process）：
   - noise floor = baseline 重跑兩次時，loss 與 LoRA 梯度的相對 L2 差。
   - **offload：** 如果 noise floor 是 0，offload 也要逐位元相同；否則 offload 和 baseline 的差要 ≤ 2 × noise floor。
   - **tiling：** 先切到 `pm.eval()` 關閉 dropout，再比 loss 與梯度。tiling 和 baseline 的差要 ≤ max(2 × noise floor, **5e-3**)。5e-3 是 bf16 下 GEMM 分塊不同時合理的捨入量級，事先登記，不在看到結果後調整。
4. **選擇：** 照順序，**第一個**同時通過 1–3 的方案就採用。

達標之後的下一步（另外批准）：
- 把選定的開關寫進 `sft_l1.json`，這會改變 config hash，所以要重新 dry-run 確認 367 step 的計畫不變。
- 跑 **R082c**：hf1 recheck，照原本定義判 G1／G3／G4／G6／G7，**G3 門檻不變**，約 0.22 GPU-h。
- 之後才討論 R083。

### 4.4 L1 GPU 預算（規劃上限 12 GPU-h；`lab_caps.yaml` 由使用者決定何時改）

| 項目 | GPU-h |
|---|---|
| 已用：R082 + R082b | 1.438 |
| E1 | ≤ 0.15 |
| R082c | 0.22 |
| R083 = 3.129 ÷（吞吐比例）；吞吐 ≥ 85% 這條標準的最壞情況是 3.129 ÷ 0.85 | ≤ 3.68 |
| R084 + R085 + R086 | 4.5 |
| **合計** | **≤ 9.99** |

- 依「吞吐 ≥ 85%」的最壞情況，L1 合計 ≤ 9.99 GPU-h，在 12 GPU-h 規劃上限內，留約 2 GPU-h 給一次失敗重跑。
- 但仍然超過計畫原本的 9.0 停止線，所以計畫 §8 的停止線要在 R083 前由使用者重新設定。
- 計算：1.438 + 0.15 + 0.22 + 3.129 / 0.85 + 4.5 = 1.438 + 0.15 + 0.22 + 3.681 + 4.5 = 9.989。

---

## 5. 各技術：實作位置、原理、取捨與已知限制

### 5.1 Activation Offloading（`memory.activation_offload`、`backbone_context`）

- **原理：** PyTorch 的 `saved_tensors_hooks(pack, unpack)` 會在 autograd「為 backward 存張量」時呼叫 `pack`，backward 要用時呼叫 `unpack`。pack 把 GPU 張量複製到 host 記憶體並回傳 host 副本，原本的 GPU 張量就沒有引用、可以被釋放；unpack 再複製回 GPU。開啟 gradient checkpointing 時，外層 hook 只會看到每層 checkpoint 的輸入（§1.3），所以搬的只有 32 個邊界。
- **用既有實作：** 複製語意和 PyTorch 內建的 `torch.autograd.graph.save_on_cpu` 相同（pinned 時 non_blocking 複製）。只多了兩點：
  1. < 1 MiB 的張量不搬；
  2. `auto` 模式在 pinned 配置失敗時改用 pageable，而且這個狀態跨樣本保留，只記錄一次警告。
- **只包住 backbone 的 forward**：分塊 CE 不在範圍內，避免每次複製 lm_head 權重。
- **取捨：** 預期可省約 4.0 GiB。32 個邊界共 4.21 GiB，扣掉留在 GPU 的第 0 層約 0.13 GiB。代價是每筆長樣本來回搬約 8.4 GiB，PyTorch 的 `save_on_cpu` 不會預取，所以是同步等待。估計 pinned 時 +4–8%，pageable 時 +15–25%，E1 實測。
- **已知限制：**
  1. 第 0 層輸入（leaf）留在 GPU；
  2. WSL 上 pinned 記憶體有限，`auto` 會退回 pageable，速度較慢；
  3. host RAM 要多約 4.2 GiB；
  4. 沒有預取、沒有和計算重疊（沒有自建這部分，原則是先用最簡單的）；
  5. fla 的情況只在原始碼層面確認過，沒有在 GPU 上跑過。

### 5.2 Sequence-tiled MLP（`memory.tiled_forward`、`apply_tiled_mlp`）

- **原理：** MLP 對每個 token 各自計算，所以把 [1, L, H] 沿 L 切段。
  - forward 在 `no_grad` 下逐段計算再接起來，只用 `save_for_backward` 存輸入 x，並記下 CPU／CUDA 的 RNG 狀態；
  - backward 時用 `fork_rng` 還原 RNG，逐段建立小計算圖、反傳、立刻丟掉；
  - LoRA 參數的梯度由內層 `autograd.backward` 直接累加到 `.grad`，對 x 的梯度則寫回對應的段落。
  - 這是 ALST 的 TiledMLP 作法（arXiv:2506.13996）。
- **為什麼自己寫：** 成熟的實作在 DeepSpeed（ALST）裡，實驗室環境沒有安裝 DeepSpeed，只為這一個 autograd Function 引入整個 DeepSpeed 不划算。自寫版本約 50 行，用 PyTorch 公開的 `autograd.Function` 與 `fork_rng`，並由測試驗證只存 x、同時最多一個分段。
- **取捨：** 預期省 2.8–3.3 GiB（依 E1 確認峰值位置）。代價是 MLP 多算一次 forward，約 +13%。
- **已知限制：**
  1. **dropout 遮罩逐段產生，和不分段不逐位元相同**（§2.4）；
  2. 如果峰值其實發生在 attention 的 backward，能省的較少；
  3. 透過替換 `layer.mlp.forward` 實作，依賴 Qwen3.5 的 MLP 只接受一個參數 x；
  4. CUDA RNG 的還原只在 CPU 驗證過（CPU 的 RNG）。

### 5.3 Per-process Memory Limit（`memory.apply_mem_cap`）

- **原理：** `torch.cuda.set_per_process_memory_fraction(cap / total)`。caching allocator 要超過上限時，會先釋放沒在用的 cache 再重試，仍然不夠才 OOM。
- **取捨：** 本身不省記憶體；把預算變成程式自己執行的上限，壓住碎片，也讓結果不受桌面或遠端桌面佔用的影響。
- **已知限制：**
  1. 只管 allocator，不包含 CUDA context 與 kernel 映像（約 0.29 GiB）；
  2. 單獨使用時，baseline 的 allocated 22.35 GiB 本來就超過 22.0，一定 OOM，必須搭配 5.1 或 5.2；
  3. 碰到上限時清 cache 會有少量額外時間，E1 會記錄 `num_alloc_retries`。

---

## 6. Engineering Learning Notes：Forward、Backward 與 GPU 記憶體生命週期

以一筆 27.5k token 的樣本、32 層為例。GiB 數字是研究報告的估計。

### 6.1 Baseline（現行：每層 checkpoint）

```
forward:  emb ─▶ [L0] ─▶ [L1] ─▶ … ─▶ [L31] ─▶ norm ─▶ hidden ─▶ (target 位置) CE
          每層只把「自己的輸入」交給 autograd 保存（checkpoint 邊界，0.13 GiB／層）
          層內的中間結果算完就丟
          forward 結束：GPU 上有 權重 8.0 + 邊界 32 × 0.13 = 4.2 + LoRA／Adam 0.45

backward: 從 L31 往回
          到 Lk：用保存的輸入重跑 Lk 的 forward → 層內中間結果全部重新出現（約 9.7 GiB，含反傳暫存）
                 → 反傳 Lk → 中間結果釋放 → Lk 的邊界釋放
          峰值 = backward 剛開始（L31 的中間結果出現、32 個邊界都還在）
               ≈ 8.0 + 4.2 + 9.7 + 0.45 ≈ 22.35 GiB allocated
```

### 6.2 加上 Activation Offloading

```
forward:  每層的輸入一交給 autograd，就被 pack 複製到 CPU，GPU 上那份立刻可以釋放
          （第 0 層例外：它是 leaf，autograd 直接持有）
          forward 結束：GPU 上只剩 權重 + 第 0 層邊界 0.13 + LoRA／Adam

backward: 到 Lk：unpack 把 Lk 的輸入從 CPU 搬回 GPU（0.13 GiB）→ 重算 → 反傳 → 全部釋放
          峰值 ≈ 8.0 + 0.13 + (1 個邊界) + 9.7 + 0.45 ≈ 18.4 GiB allocated（估計）
代價：     每層多兩次 PCIe 複製（D→H、H→D），每筆共約 8.4 GiB；數值完全不變
```

### 6.3 改用 Sequence-tiled MLP

```
forward（含 backward 時的重算）:
          Lk 的 MLP：x 切成 7 段 × 4096 token，逐段算完接起來，只保存 x，不保存 [L, 9216] 中間結果
backward: 反傳 Lk 時，先輪到 MLP：
            段 1：重算段 1 的 MLP（一小段的中間結果）→ 反傳 → 丟掉
            段 2：…（同一時間只有一段）
          再反傳 attention（它的中間結果在整層重算時已經出現，這段期間一直在）
          峰值 ≈ 8.0 + 4.2 + (9.7 − MLP 約 3.3 + 一段約 0.5) + 0.45 ≈ 19.6 GiB allocated（估計；前提是峰值落在 MLP backward）
代價：     MLP 的 forward 多跑一次（原始 forward、整層重算、逐段重算，共 3 次）；dropout 遮罩逐段產生
```

### 6.4 加上 Per-process Memory Limit（22 GiB）

```
allocator：每次要向驅動要新記憶體前，先檢查「reserved + 這次要的量 ≤ 22 GiB」
           超過 → 先把沒在用的 cache 還給驅動，再試一次 → 還是不夠 → OOM（在 22 GiB，而不是 24 GiB）
效果：     不會再像 R082 那樣「超過實體顯存 → WSL 退到系統記憶體 → 速度掉 17 倍」；
           要嘛在預算內正常跑，要嘛在預算處明確失敗
```

### 6.5 三件事的分工

- offload 和 tiling 是兩種**減少同時存在的 activation** 的方法，各自針對不同的部分：offload 處理 32 個邊界，tiling 處理單層裡 MLP 的中間結果。
- 上限不減少任何東西，它的作用是讓「超出預算」變成可預期、可重現的失敗，而不是依賴機器當下的狀態。
- 這就是為什麼 E1 讓每個方案都搭配上限一起量：通過時同時證明「省得夠」以及「在固定預算下穩定」。

---

## 7. E1 準備完成（2026-12-13，使用者批准「E1 準備」，0 GPU-h）

- **`training/sft/mem_probe.py`（新）：** 照 §4 的 sequential 設計。
  - 判定常數寫在檔案開頭：上限 22.0、理想值 21.0、吞吐比例 0.85、R082b 參考速度 1,402、noise 倍數 2、tiling 絕對容差 5e-3、取最長 3 筆、tile 長度 4096。測試也把這些數字寫成 assert。
  - baseline 的計時和 snapshot 分兩次跑，因為記錄 history 會拖慢 allocator，影響計時。
  - 數值比對用的樣本，是 train 裡長度最接近 8,192 token 的那一筆。
  - 「沒有方案達標」記成結果，不當作程式失敗。
- **`adlresearch/sft_run.py`：** 新增 `--milestone L1 --mode probe`，run id **R082m**，預設宣告 0.15 GPU-h。manifest 記錄 `mem_probe.chosen` 與各方案的判定，所以 GPU 時數會記到帳本。
- **runbook §7c：** 指令草稿，標明「尚未批准執行」。
- **測試：**
  - `training/tests/test_mem_probe.py` 9 個：判定規則的每一種失敗原因、邊界值（22.0 算通過）、baseline OOM 時改用 R082b 參考速度、選擇順序、設定檢查；
  - `tests/test_l1_gate2.py` 1 個：probe 模式寫出 R082m 的 manifest。
- **pytest：** `training/tests` **126 passed**（實驗室同版本 torch／transformers／peft）、`tests` **444 passed**。
- **限制：** `run_probe` 的 GPU 部分（載入模型、量測、snapshot）無法在 CPU 上執行，所以只測了它之前的設定檢查和全部判定邏輯。第一次在 3090 上跑，就是它的實際驗證。

## 8. R082m 第一次執行：INVALID（工程錯誤，2026-12-13）

- **已驗證：**
  - commit `ea2ccff`；在 baseline 第一筆樣本的 **forward** 就出現 `RuntimeError: CUDA driver error: out of memory`，程式中止。
  - 帳本記錄 0.01 GPU-h，L1 已用 1.448 / 10.0。
- **原因：**
  1. HF `from_pretrained` 載入後模型在 eval 模式，而 `GradientCheckpointingLayer` 只在 training 模式才做 checkpointing。G3 和 smoke 在量測前都會呼叫 `pm.train()`，probe 沒有，所以每一層的 activation 都被保留，forward 就超過顯存。
  2. 開啟 `expandable_segments` 時，驅動拒絕配置拋出的是一般的 `RuntimeError`，不是 `torch.cuda.OutOfMemoryError`，所以 probe 沒有把它當成「OOM 結果」記錄，而是直接中止。
  3. 同樣原因，原本的「eval 模式數值比對」（`pm.eval()`）也會關掉 checkpointing；這一點在這次執行中還沒跑到。
- **修正：**
  - 建立 context 後呼叫 `ctx.pm.train()`；
  - 新增 `is_oom()`，兩種 OOM 都當作結果記錄；
  - 新增 `dropout_off()`，只把 Dropout module 切成 eval，decoder layer 維持 training，所以 checkpointing 保持開啟。
- **回歸測試**（修正前會失敗，已確認）：
  - CPU 端到端測試，用假的 CUDA 與 4 層小模型跑完整的 `run_probe`：所有有梯度的 pass 都必須在 checkpointing 之下，而且 driver OOM 要被記成 OOM 繼續跑；
  - `dropout_off` 只關 dropout；
  - `is_oom` 判斷兩種 OOM 形式。
- **pytest：** `training/tests` 129 passed、`tests` 444 passed。
- **重跑：** R082m 的 manifest 狀態是 failed，用同一行指令重跑會新增一個 session，時數累計在同一個 run，宣告 0.15 GPU-h 不變。判定規則沒有改。

## 9. R082m 第二次執行：INVALID（工程錯誤，2026-12-15）

- **已驗證：**
  - commit `3b57a3d`；兩次執行累計 0.040 GPU-h，L1 已用 1.478 / 10.0。
  - **baseline 已經量到**，train 最長 3 筆，沒有 OOM，Sysmem Fallback 已關：

    | 樣本 | token | 秒 | tok/s | peak allocated | peak reserved |
    |---|---|---|---|---|---|
    | B0_r1_buyer_p1/25 | 27,272 | 37.04 | 736（第一次呼叫，含 kernel 編譯） | 21.864 | 22.328 |
    | B0_r1_buyer_p1/28 | 27,138 | 21.11 | 1,286 | 21.796 | 22.270 |
    | B0_r1_buyer_p1/24 | 27,128 | 19.31 | 1,405 | 21.791 | 22.270 |

  - 接著在 snapshot 那一步（開啟 `_record_memory_history` 後重跑最長的一筆），backward 拋出 `SystemError: run_backward returned NULL without setting an exception`，程式中止。後面的步驟都沒有跑到，也沒有留下 `mem_probe.json` 和 snapshot。
- **可能的解釋：**
  - baseline 的 reserved 22.33 GiB，已經貼近這次機器的可用量：其他程式佔 1,134 MiB，可用約 22.6 GiB 再減掉 CUDA context。開啟 history 後再跑一次，可能在 backward 執行緒裡遇到 driver OOM，而例外在 autograd engine 裡遺失。這點沒有驗證。
  - train 樣本的 reserved（22.27–22.33）比 R082b G3 用的 val 樣本（22.96）低，和研究報告估的「train 較短、只差約 1%」方向一致，但差距比線性估計大。
- **修正**（判定規則不變）：
  1. snapshot 改到最後才做，先回到 baseline 設定（關 offload、移除 tiling、上限恢復 1.0）。任何失敗只記錄在 `mem_probe.json["snapshot"]`，不影響前面的結果。stack 改用 `stacks="python"`。
  2. 每個方案量測前，先用數值比對的樣本跑一次不計時的暖機。第一次呼叫會編譯 fla 的 Triton kernel，造成 736 tok/s 的偏低值；原本 baseline 的中位數會因此偏低，讓 0.85 的門檻變得比較容易過。
  3. 新增 `memory.remove_tiled_mlp`。
- **回歸測試**（3 個，已確認修正前會失敗）：snapshot 那一步崩潰時，量測結果仍保留；snapshot 在最後、而且是 baseline 設定；每個方案都先暖機。另外新增 `remove_tiled_mlp` 的測試。
- **pytest：** `training/tests` 133 passed、`tests` 444 passed。
- **預算：** 第三次執行預計約 0.13–0.15 GPU-h，R082m 合計約 0.17–0.19，會超過 E1 的 0.15 目標約 0.02–0.04，原因是兩次工程失敗。宣告值改為 0.2。

## 10. R082m 第三次執行：完成，選定 **offload**（2026-12-15）

commit `8d081fa`；R082m 三次執行合計 **0.103 GPU-h**，低於 E1 的 0.15 目標；L1 已用 1.541 / 10.0。

**已驗證**（train 最長 3 筆，每個方案先暖機，Sysmem Fallback 已關，可用顯存約 22.6 GiB）：

| 設定 | tok/s（3 筆） | 中位數 | peak allocated（GiB） | peak reserved（GiB） | OOM |
|---|---|---|---|---|---|
| baseline | 1,378.6／1,278.5／1,378.9 | 1,378.6 | 21.79–21.86 | 22.31–22.39 | 無 |
| offload＋上限 22 GiB | 1,010.6／1,323.7／1,322.6 | 1,322.6 | 18.15–18.20 | **18.56–18.62** | 無 |

- **記憶體：** 通過。reserved 降低 3.77 GiB（22.39 → 18.62），低於 22.0，也低於理想值 21.0。研究報告的估計是約 4.0 GiB。allocator 沒有發生 retry 或 OOM。
- **吞吐：** 通過。中位數 1,322.6 ≥ 0.85 × 1,378.6 = 1,171.8，達到 baseline 的 95.9%。
  - offload 的第一筆只有 1,010.6 tok/s。暖機用的是 8k 樣本，第一次搬運 27k 的邊界時，可能要先配置更大的 pinned 記憶體；這點沒有驗證。R083 的穩定狀態應以後兩筆為準。
- **數值：** 通過。數值比對樣本是 8,222 token 的 `e0_m0/B0_r1_buyer_p1/2`。
  - baseline 重跑兩次的差（GPU 本身的不確定性）：train 0.0067、eval 0.0066，不是 0。bf16 加上 fla／cuBLAS 的 backward 不是逐位元可重現的。
  - offload 和 baseline 的差：0.0070 ≤ 2 × 0.0067 = 0.0134。
- **pinned memory：** 這台 WSL 可以使用。累計 16.82 GiB 都是 pinned，沒有改用 pageable（`pin_fallbacks` 0）。
- **tiled MLP：** 沒有執行，因為 sequential 規則在 offload 通過後就停止。

**snapshot：**
- 回到 baseline 設定後的 snapshot 那一步，第二次出現 `SystemError: run_backward returned NULL without setting an exception`，`oom: False`。這次已經改成 `stacks="python"`，而且 baseline 的正常量測都沒有 OOM。
- 所以這是「開啟 `_record_memory_history` 時做 backward」會穩定重現的問題，可能和 checkpoint、fla 或 history 記錄的互動有關，原因未查明。
- snapshot 仍有寫出（1.9 MB，只到出錯為止），存放在 `runs/R082m/baseline_snapshot.pickle`。
- 這不影響 E1 的判定。

**可能的解釋與尚未回答：**
- offload 的速度損失約 4%，比估計的 4–8% 好。
- R083 會不會在某一步遇到比 train 最長樣本更高的峰值？R083 一步最多累積 3 筆樣本，但是逐筆 backward，峰值由單筆決定，所以 probe 已經涵蓋最壞情況。另外，optimizer state 0.23 GiB 在 probe 中不存在，但 18.6 + 0.23 仍遠低於 22。
- G3（val 樣本 27.5k、含 optimizer step）照原定義要在 R082c 判定。

**預算重估**（以 offload 的速度比例 0.9594 換算 R083）：
- R083 ≈ 3.129 / 0.9594 = 3.26 GPU-h；
- L1 合計 ≈ 1.541（已用）+ R082c 約 0.25 + 3.26 + 4.5 = **9.55 GPU-h**；
- 低於 10.0 上限、超過計畫原本 9.0 的停止線，也在 12 GPU-h 的規劃上限內。

**下一步**（需要另外批准）：
- 把 `offload_activations: true, mem_cap_gib: 22.0` 寫進 R082c 用的設定；
- 跑 R082c（hf1 recheck，G1／G3／G4／G6／G7，G3 門檻不變）。

## 11. R082c：Gate 2 hf1 recheck（offload 設定）**PASS**（2026-12-16）

commit `9c1ab3a`，設定 `training/configs/sft_l1_offload.json`（`offload_activations: true`、`mem_cap_gib: 22.0`），實際 **0.230 GPU-h**，L1 已用 **1.772 / 10.0**。

**已驗證**（照原定義判定，門檻未改動）：

| 檢查 | 結果 | 數值 |
|---|---|---|
| G1 | PASS | trainable 與理論值相同 |
| G3 | PASS | 最長 3 筆 val（27,399–27,578 token，含 backward 與 AdamW step）：peak allocated 18.43–18.65 GiB，peak reserved 19.07–19.15 GiB ≤ budget 22.699 − 0.25 = 22.449（餘裕 3.30 GiB）；R082b 同樣 3 筆是 22.90–22.96（INVALID） |
| G4 | PASS | 相對誤差 ≤ 0.02 |
| G6 | PASS | smoke 20 步平均 1,347.6 tok/s，最低 1,299.2，參考值 1,340.5；守門沒有觸發；peak 18.44 GiB。是 R082b（1,401.5）的 96.2% |
| G7 | PASS | 訓練前為 0，smoke 後 > 0 |

- offload：累計搬運 14.17 GiB，全部使用 pinned 記憶體，沒有退回 pageable。allocator 沒有發生 retry 或 OOM。
- **重估：** R083 = 14,872,883 ÷ 1,348 tok/s = 3.07 h，加上 val forward 0.19 h，共 **3.254 GPU-h**。
  - `gate2.md` 的「合計 8.254」是用計畫值 R082 0.5 算的。改用實際已用時數：1.772 + 3.254 + 1.5 + 1.8 + 1.2 = **9.53 GPU-h**。
  - 這低於 10.0 的上限，但超過計畫 §8 的 9.0 停止線，而且只剩 0.47 GPU-h 的餘裕。
- **可能的解釋：**
  - G3 的 reserved 比 R082m probe 高約 0.5 GiB（19.15 vs 18.62），可能來自 AdamW state 與 val 樣本稍長。
  - G6 速度是 R082b 的 96.2%，和 probe 量到的 95.9% 一致。
- **尚未回答：**
  - R083 完整 367 步中，pinned 記憶體會不會長期累積造成問題（host RAM 31 GB）。
  - offload 在長時間訓練下的速度是否穩定；`sft.train` 的吞吐守門會偵測並存檔停下。

**R083 前需要的事**（都需要使用者決定；R083 尚未批准）：
1. 批准 R083（約 3.25 GPU-h；計畫 §6.3 已登記「訓練內分段 gate：無」）。
2. 調高 `lab_caps.yaml` 的 L1 上限（規劃上限 12.0），並重設計畫 §8 的 9.0 停止線。
3. 程式：`sft_run --milestone L1 --mode full` 目前固定使用 `sft_l1.json`。要讓 R083 使用 offload 設定，需要讓 full 模式也接受 `--l1-config offload`，並補上測試；這部分是 CPU 工作。
