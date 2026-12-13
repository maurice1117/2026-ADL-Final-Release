# L1 記憶體工程研究（CPU-only，2026-12-13）

範圍：使用者要求重新檢視 L1 的記憶體設計，**讓訓練程式在固定的 GPU 記憶體預算內穩定運作，而不是讓硬體環境去配合程式**。

- 工程目標：PyTorch peak reserved ≤ **22.0 GiB**。
- 既有 G3 驗收門檻不變：reserved ≤ budget − 0.25 GiB。
- 本研究不用 GPU、不改訓練程式、不跑 R083，也不改訓練資料、LoRA rank、context length、loss。

相關文件：計畫 `EXPERIMENT_PLAN_LORA_L1.md` §14.2–14.3、ticket `.scratch/lora-l1/issues/03-r082-gate2.md`。

---

## 0. 結論摘要

1. **峰值發生在 backward 剛開始的時候。** 當下同時在顯存裡的有四樣東西：
   - 模型權重，約 8.0 GiB；
   - 32 層的 checkpoint 邊界（每層的輸入 hidden state），4.21 GiB；
   - 一層重算出來的 activation 與 backward 暫存，約 9.7 GiB；
   - LoRA 與 optimizer，0.45 GiB。

   allocated 22.35 GiB 幾乎都是 activation 與權重。allocator 碎片在 R082b 只剩 0.60 GiB。
2. **要達到 22.0 GiB，reserved 至少要減 0.96 GiB。** 光靠 allocator 調整做不到，因為碎片最多只能再省約 0.6 GiB。必須減少 activation。
3. **有兩個方案能在不改研究設計、數值等價的前提下省超過 1 GiB：**
   - **Activation offloading**（把 checkpoint 邊界搬到 CPU）：可省約 4.1 GiB。省下的量和峰值落在哪一步無關，所以最可靠。風險是 WSL 的 pinned memory 有限制，搬運可能變慢。
   - **Sequence-tiled MLP**（MLP 沿序列分段計算，backward 時逐段重算）：估計可省約 3.3 GiB，計算量多約 13%。風險是如果峰值其實落在 attention 的 backward，省下的會變少。
4. **Selective Activation Checkpointing（SAC）不能省記憶體。** 它的方向剛好相反：多存一些中間結果來少算，是用記憶體換速度。
5. **Per-process memory limit 本身不省記憶體。** 它把「22 GiB」變成程式自己執行的上限：超過時在 22 GiB 就 OOM，不會依賴桌面或遠端桌面剩多少顯存，也不會默默退到系統記憶體。應該和實際省記憶體的方案一起用。
6. **建議順序：**
   - 先在 CPU 上實作並測試，不花 GPU-h。
   - 再跑一次約 0.1 GPU-h 的「記憶體量測 probe」：只量最長的 3 筆 train 樣本，比較 4 種組合，並存下 PyTorch memory snapshot，確認峰值實際落在哪一步。
   - 用 probe 結果選定方案後，再重跑 hf1 recheck（R082c，約 0.22 GPU-h）。
   - L1 總時數會落在 9.4–10.1 GPU-h，超過 9.0 的停止線，需要使用者調高上限（§6）。

---

## 1. R082／R082b 記憶體拆解

### 1.1 量測值（最長 3 筆 val，27,399–27,578 token，含 backward 與 AdamW step）

| Run | allocator 設定 | peak allocated（GiB） | peak reserved（GiB） | 碎片 = reserved − allocated |
|---|---|---|---|---|
| R082 | 預設 | 22.139／22.364／22.275 | 24.195／24.312／24.469 | 2.06／1.95／2.19 |
| R082b | `expandable_segments:True` | 22.133／22.353／22.269 | 22.957／22.957／22.898 | 0.82／0.60／0.63 |

- allocated 兩次幾乎一樣：`expandable_segments` 不改變需要多少記憶體，只減少碎片。
- 碎片從約 2.1 GiB 降到約 0.6 GiB。

### 1.2 整張卡的分配（R082b G3 開始時：total 24.000、free 14.611、本 process 已 reserved 8.088）

| 項目 | GiB | 來源 |
|---|---|---|
| 其他 process（Windows 桌面、遠端桌面、其他應用程式） | 1.016 | 2026-12-13 閒置時 nvidia-smi 量到 1,040 MiB |
| 本 process 的 CUDA context 與 kernel 映像（cuBLAS、fla Triton 等） | 約 0.285 | 24.0 − 22.699 − 1.016（推算，不是直接量測） |
| **本 process 可用的 budget** | **22.699** | free + reserved_before |
| PyTorch peak reserved | 22.957 | 超過 budget 0.258 GiB（當時 Sysmem Fallback 是預設值，推測這部分放到了系統記憶體） |
| R082 的 PyTorch peak reserved | 24.469 | 超過 budget 1.77 GiB，所以速度掉了約 17 倍 |

### 1.3 allocated 22.353 GiB 的組成（最長 val 樣本，L = 27,564）

| 組成 | GiB | 依據 |
|---|---|---|
| 權重（bf16）、LoRA 參數（fp32）與 G3 前已存在的張量 | 8.088 | 量測：reserved_before，G3 開始前先跑過 `empty_cache` |
| LoRA 梯度（fp32） | 0.114 | 30,474,240 × 4 B |
| AdamW 兩個 moment（fp32） | 0.227 | 30,474,240 × 8 B |
| 32 層 checkpoint 邊界（每層輸入 hidden，bf16） | 4.206 | 32 × L × 2560 × 2 B |
| **一層重算的 activation 與 backward 暫存** | **約 9.7** | 用總量減上面各項，等於每 token 約 379 KB |

- 「一層重算」這 9.7 GiB 是推算的剩餘量。它包含該層 attention 與 MLP 存下的張量、兩個 RMSNorm 的 fp32 upcast，以及 backward 過程中同時存在的梯度。
- 要確切知道峰值落在哪一個運算，需要 GPU 上的 memory snapshot，見 §5 E1。

### 1.4 CPU probe：一層存了哪些張量（不用 GPU）

方法：
- 用 Qwen3.5-4B 的真實 config 建一個 4 層的隨機權重模型（3 層 linear attention、1 層 full attention），掛上 L1 的 LoRA（r = 16、dropout 0.05、200 module 的 regex）。
- L = 1,024，不開 checkpointing。
- 用 `torch.autograd.graph.saved_tensors_hooks` 統計每個子模組為 backward 存下的張量位元組數，同一塊 storage 只算一次，參數不算。
- 腳本：scratchpad `act_probe.py`（暫存，沒有放進 repo）。

| 子模組 | 每 token 存的位元組（CPU） | 備註 |
|---|---|---|
| MLP（每層） | 170,176 | bf16 的 gate、up、act 三個 [L, 9216] 共 55,296；**LoRA 的 fp32 輸入副本**：down_proj 輸入 [L, 9216] fp32 兩份 73,728、gate/up 輸入 [L, 2560] fp32 共 40,960 |
| full attention | 152,210 | 包含 LoRA 的 fp32 輸入副本 |
| linear attention | 365,682–419,126 | **CPU 跑的是 torch fallback，不是 fla kernel，不能代表 GPU** |
| layer norm 等（不屬於上面兩者） | 約 20,500／層 | RMSNorm 的 fp32 upcast |

發現：
- **PEFT 預設把 LoRA 權重放在 fp32**（`autocast_adapter_dtype=True`），所以每個 LoRA module 都會把 bf16 輸入複製成 fp32。光 MLP 一層，這些副本就佔 MLP 存量的一半以上。
- 換算到 GPU（CUDA 的 dropout 遮罩是 1 byte 的 bool，CPU 版本會多算），MLP 每 token 約 127 KB，L = 27,564 時約 **3.26 GiB**；用 CPU 的數字則是 4.37 GiB。

---

## 2. 目前已經用了哪些記憶體優化

| 技術 | 實作位置 | 效果 |
|---|---|---|
| 只訓練 LoRA，base 凍結 | `get_peft_model`，r = 16 | base 沒有梯度和 optimizer state，只有 0.45 GiB 的 LoRA 狀態 |
| bf16 權重 | `from_pretrained(dtype=torch.bfloat16)` | 權重約 8 GiB |
| 每一層都做 gradient checkpointing（non-reentrant） | `train.py:165-167`、`gate2_l1.py:468-470`：`gradient_checkpointing_enable({"use_reentrant": False})` 加上 `enable_input_require_grads()` | forward 時每層只存輸入，backward 時一次重算一層。沒開的話，32 層 × 約 379 KB/token × 27.5k 約 300 GiB，所以確定有生效 |
| 一次只對一筆樣本做 forward／backward | `train.py` 的 step loop：同一個 step 的樣本逐筆 `backward()`、梯度累加 | activation 一次只有一筆樣本，不會因為一個 step 放好幾筆而加倍 |
| 只對 target 位置算分塊 CE | `losses.chunked_ce_sum`（只取 target、再分塊乘 lm_head） | 不產生 27.5k × 248,320 的完整 logits（bf16 約 12.7 GiB） |
| `use_cache=False` | 兩處 | 訓練時不存 KV cache |
| fla 與 causal-conv1d 快速 kernel | `kernels.kernel_status`；R082b `enabled: true` | 避免 torch fallback 很大的中間張量 |
| `expandable_segments:True` | `throughput.set_alloc_conf`（R082b 起） | 碎片 2.1 → 0.6 GiB |
| 速度守門（不省記憶體） | `throughput.ThroughputGuard` | 偵測「退到系統記憶體」造成的變慢，存檔後停下 |

---

## 3. 各方案的原理與在 L1 的適用性

### 3.1 CUDA allocator 調整（`PYTORCH_CUDA_ALLOC_CONF`）

- **原理：** PyTorch 的 caching allocator 會把釋放的區塊留著重用，所以 reserved ≥ allocated，差額就是碎片。`expandable_segments` 讓一個 segment 可以往後延伸，減少「大小剛好不合」造成的碎片。其他選項：
  - `garbage_collection_threshold`：快到上限時主動釋放沒在用的 cache；
  - `max_split_size_mb`：限制大區塊被切碎，主要在沒有 expandable segments 時有用；
  - `roundup_power2_divisions`：調整配置大小的取整方式。
- **在 L1：** 已經導入 `expandable_segments`。剩下的碎片是 0.60 GiB，就算全部消除，reserved 也只能到約 22.35，**達不到 22.0**，因為 allocated 本身已經是 22.35。
- **預期：** 再省 0–0.4 GiB（估計）。數值完全不變，工程成本只是改環境變數，吞吐幾乎不受影響。
- **定位：** 輔助手段，不能單獨解決。

### 3.2 Gradient checkpointing（現行：每層一個 checkpoint 區段）

- **原理：** forward 時不存層內的中間結果，只存每層的輸入（checkpoint 邊界）。backward 到那一層時，再跑一次那層的 forward 把中間結果算回來。代價是 forward 多算一次（[Chen et al. 2016](https://arxiv.org/abs/1604.06174)）。
- **在 L1：** 已經是每層都 checkpoint。還剩兩塊大的：
  - 32 層的邊界，4.21 GiB；
  - 重算一層時，該層所有中間結果同時存在，約 9.7 GiB。
- **巢狀 checkpoint（把一層再切成 attention、MLP 兩段）：** 要省記憶體，必須把**前面那段（attention）**另外包成 checkpoint。原因是 backward 先算 MLP，如果只包 MLP，MLP backward 時 attention 重算出來的張量仍然在顯存裡，峰值不會下降。包 attention 之後，峰值從「attention + MLP」變成「兩者中較大的那個」，大約省掉 MLP 那一份。代價是 attention 要多算一次 forward，step 時間約 +12%（FLOPs 估計見 §4）。數值完全不變，因為 checkpoint 會保存並還原 RNG 狀態，dropout 遮罩相同。

### 3.3 Selective Activation Checkpointing（SAC）

- **原理：** 在 checkpoint 區段裡，挑選某些運算的輸出在 forward 時就存下來，backward 時就不用重算。例如存下 matmul 的輸出、只重算便宜的逐元素運算。PyTorch 2.4 起的 `torch.utils.checkpoint.create_selective_checkpoint_contexts` 就是做這件事；Megatron 的 selective recompute 也是同一類（[Korthikanti et al. 2022](https://arxiv.org/abs/2205.05198)）。
- **在 L1：** 不適用。SAC 的出發點是每層 checkpoint「什麼都不存」，然後多存一些來減少重算，所以**記憶體只會增加**，換來的是速度。L1 現在缺的是記憶體。
- **以後可能的用途：** 如果 offloading 或 tiling 省出很多記憶體，SAC 可以拿一部分回來換速度。目前不建議。

### 3.4 Activation offloading（把 checkpoint 邊界放到 CPU）

- **原理：** forward 時把每層的 checkpoint 邊界（[L, 2560] bf16，每層 0.13 GiB）非同步複製到 CPU 記憶體。backward 到那一層前再預取回 GPU。可以用 PyTorch 的 `torch.autograd.graph.saved_tensors_hooks` 或 `save_on_cpu` 實作。ALST 就是這樣訓練長序列的，文中寫搬運成本相對於長序列的計算可以忽略（[Bekman et al. 2025, arXiv:2506.13996](https://arxiv.org/abs/2506.13996)）。
- **在 L1：**
  - 可省約 4.1 GiB（4.21 GiB 減去同時在 GPU 上的 1–2 層預取緩衝）。
  - 峰值在 backward 起點，那時 32 個邊界幾乎都還在，所以**不論峰值落在哪一個運算都省得到**。
  - 搬運量：每筆 27.5k 樣本來回共約 8.4 GiB。PCIe 6–12 GB/s 時約 0.75–1.5 s，一個 step 的計算約 19.7 s，所以完全沒有重疊時也只多 4–8%。
- **風險：**
  - NVIDIA 的 CUDA on WSL 文件把 pinned system memory 列為已知限制，可用量有限（[CUDA on WSL User Guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)）。pinned memory 不夠時會退回 pageable 複製，速度可能慢 2–4 倍；那樣 overhead 會到約 15–25%。這要在 3090 上量。
  - 系統 RAM 要多出約 4.2 GiB，目前 `.wslconfig` 的記憶體夠用，但要確認。
- **數值：** 完全不變，只是搬位置。
- **工程成本：** 中等。要和 HF 的 non-reentrant checkpoint 正確配合，只搬邊界、不搬重算時產生的張量，並在 CPU 上測試梯度完全相同。

### 3.5 Per-process memory limit

- **原理：** `torch.cuda.memory.set_per_process_memory_fraction(f)` 限制這個 process 的 caching allocator 最多用 total × f。超過時 allocator 會先釋放沒在用的 cache 再重試，還是不夠才丟 OOM（[PyTorch 文件](https://docs.pytorch.org/docs/main/generated/torch.cuda.memory.set_per_process_memory_fraction.html)）。它只管 allocator，不包含 CUDA context 和 kernel 映像。
- **在 L1：** **不省記憶體**，但把 22.0 GiB 變成程式自己執行的上限，好處有三個：
  1. 不管桌面或遠端桌面佔了多少顯存，都在 22.0 停下，不會像 R082 那樣默默退到系統記憶體變慢。
  2. 碰到上限時會先清 cache，碎片造成的 reserved 會被壓回來。
  3. 只要「其他 process + context ≤ 24.0 − 22.0 − 0.25 = 1.75 GiB」，G3 就會過；目前是 1.30 GiB。
- **數值：** 不變。**吞吐：** 接近上限時多了清 cache 的動作，影響很小。**工程成本：** 低，一行加上設定與測試。
- **限制：** 單獨使用時，allocated 22.35 GiB 本來就超過 22.0，一定會 OOM。必須搭配 3.4 或 3.6 之類真正省記憶體的方案。

### 3.6 補充一：Sequence-tiled MLP（不在原清單，但對症）

- **原理：** MLP 對每個 token 的計算是獨立的，所以可以把 [L, 2560] 沿序列切成幾段（例如 4,096 token 一段），一段一段算，每段只存輸入，backward 時逐段重算。MLP 的 [L, 9216] 中間張量就從「整條序列」變成「一段」。這是 ALST 的 TiledMLP（[arXiv:2506.13996](https://arxiv.org/abs/2506.13996)）。
- **在 L1：**
  - MLP 存量估計 3.26 GiB（GPU 換算），變成一段的量（4k token 約 0.5 GiB），約省 2.8–3.3 GiB。
  - **前提：** 峰值發生在 MLP backward 時，那時 attention 的張量也同時存在。如果峰值其實發生在 attention 自己的 backward（fla 的 backward 暫存很大），這個方案省得就少。CPU 上無法確定，要用 E1 的 memory snapshot 判斷。
  - 計算量：MLP 的 forward 多算一次，估計 step 時間約 +13%。
- **數值：** 數學上等價。但 LoRA dropout 的遮罩改成逐段產生，和現行不會逐位元相同，統計上相同。訓練結果可以重現（固定 seed 下同一份程式結果一樣），只是不能和 R082b 的 smoke 逐位元比對。
- **工程成本：** 中等，要包住 `Qwen3_5MLP.forward`，在 CPU 上測 dropout = 0 時梯度一致。

### 3.7 補充二：LoRA 用 bf16 計算（改變數值，需另外核准）

- **原理：** PEFT 預設把 adapter 放在 fp32，所以每個 LoRA module 都會把輸入複製成 fp32（§1.4）。如果 adapter 改用 bf16 計算（保留 fp32 master 權重、計算時轉成 bf16），這些副本會減半。
- **在 L1：** MLP 估計省 0.74 GiB／層，加上 attention 的副本，總共約 1 GiB。
- **但是：** 這會改變訓練數值（adapter 的 matmul 精度），屬於改變研究設計，**不列入這一輪**。只在其他方案都不夠時，作為選項提出。

---

## 4. 方案比較

FLOPs 估計：一層 MLP 有 70.8M 參數；linear attention 的投影約 42.1M；full attention 的投影約 36.7M，再加 L² 項。在 L = 27,564 時，MLP 約佔 forward FLOPs 的 51%、attention 約 49%。一個 step 大約等於 4 次 forward（forward、重算、backward 約 2 倍），所以「多一次 MLP forward」約 +13%，「多一次 attention forward」約 +12%。

| 方案 | 預期省（peak reserved，GiB） | 吞吐影響 | 工程成本 | 數值 | 驗證的 GPU-h | 會不會改研究設計 |
|---|---|---|---|---|---|---|
| A. allocator 再調整 | 0–0.4（估計） | 約 0 | 低（環境變數） | 完全相同 | 可併入 E1 | 不會 |
| B. per-process 22 GiB 上限 | 0（但把上限變成程式行為，也壓住碎片） | 約 0 | 低 | 完全相同 | 可併入 E1 | 不會 |
| C. activation offloading（邊界放 CPU） | **約 4.1** | +4–8%；WSL pinned memory 受限時 +15–25% | 中 | 完全相同 | E1 0.1 | 不會 |
| D. sequence-tiled MLP | **約 2.8–3.3**（依峰值位置，最差可能接近 0） | +約 13% | 中 | 等價，dropout 遮罩不逐位元相同 | E1 0.1 | 不會 |
| E. 巢狀 checkpoint（attention 另包一層） | 約 min(attention, MLP) ≈ 3（估計） | +約 12% | 低–中 | 完全相同 | E1 0.1 | 不會 |
| F. SAC | 負值（會用更多記憶體） | 變快 | 中 | 完全相同 | — | 不會（但不適用） |
| G. LoRA bf16 計算 | 約 1 | 略快 | 低 | **會改變** | — | **會，需另外核准** |

**不改研究設計就能導入的：** A、B、C、D、E。F 不適用；G 要另外核准。

---

## 5. 建議的實驗順序（依成本效益）

### E0：CPU 實作與測試（0 GPU-h；需要使用者同意才開始改程式）

1. 在 config 新增工程開關（**不影響訓練數值**）：
   - `mem_cap_gib`：per-process 上限，預設 22.0；
   - `offload_ckpt`：checkpoint 邊界放 CPU，true／false；
   - `mlp_tile`：MLP 分段長度，0 = 不分段；
   - `attn_nested_ckpt`：attention 另包 checkpoint，true／false。
2. CPU 測試（AGENTS #16，預期值用程式算）：
   - 用 4 層隨機權重的小模型、dropout = 0，比較每個開關的 loss 與 LoRA 梯度和 baseline 是否一致：offload 和巢狀 checkpoint 要逐位元相同；tiling 在 fp32 下誤差 ≤ 1e-6。
   - 用 `saved_tensors_hooks` 量測每個開關讓存量減少多少，並寫成 assert。
   - `mem_cap_gib` 換算成 fraction 的算法。
3. G3 增加紀錄（**不改門檻**）：`mem_cap_gib`、各開關的值、`torch.cuda.memory_stats` 中的 `num_alloc_retries` 與 `num_ooms`。

### E1：記憶體量測 probe（約 0.1 GPU-h，只量，不判 gate）

- **假設：** C、D、E 各自能把最長的 train 樣本的 peak reserved 壓到 ≤ 22.0 GiB，吞吐損失 ≤ §4 的估計。
- **Baseline：** 現行設定（R082b 的設定），用同樣 3 筆樣本。
- **變數：** {baseline, C, D, E, C+D}，每組合都開 B（上限 22 GiB）。
- **樣本：** train 最長 3 筆（27,272／27,138／27,128 token）。R083 對 val 只做 forward，所以 train 最長的才是 R083 真正會遇到的最大 backward。**這不取代 G3**，G3 照原本定義在 E2 判定。
- **指標：** 每組的 peak allocated、peak reserved、OOM 與否、每筆 forward+backward 秒數；baseline 另存 `torch.cuda.memory._record_memory_history` 的 snapshot，確認峰值落在哪個運算。
- **預算：** 載入模型約 2 分鐘，5 組 × 3 筆 × 約 25 s 約 6 分鐘，加上 snapshot，合計 ≤ 0.15 GPU-h。
- **分段 gate：** 無。這是低於 2 GPU-h 的工程量測，結果只用來選方案，不是研究結論。

### E2：R082c（hf1 recheck，約 0.22 GPU-h）

- 用 E1 選出的組合，照原本定義重跑 G1／G3／G4／G6／G7；**G3 門檻不變**。
- 另外記錄工程目標 peak reserved ≤ 22.0 GiB 是否達成（目標，不是 gate）。
- 實際 G6 吞吐會用來重估 R083。

### 選擇規則（事先登記）

- E1 中，C 或 D 能讓 reserved ≤ 22.0 且不 OOM 時，選**吞吐損失較小**的。差距 < 3 個百分點時選 D，因為 D 不依賴 WSL 的 pinned memory，在不同機器上比較可攜。
- C、D 都不夠時，試 C+D。
- 還是不夠時，回報使用者，討論 G（需核准）或 Colab。

---

## 6. L1 GPU 預算重算

| 項目 | GPU-h |
|---|---|
| 已用：R082 1.219 + R082b 0.219 | 1.438 |
| E1 probe | 0.15（上限） |
| E2 R082c | 0.22 |
| R083 | 3.129 × (1 + overhead) |
| R084 + R085 + R086 | 1.5 + 1.8 + 1.2 = 4.5 |

| R083 overhead | R083 | L1 合計 |
|---|---|---|
| 0%（理想） | 3.13 | 9.44 |
| +5%（C，pinned memory 正常） | 3.29 | 9.59 |
| +13%（D 或 E） | 3.54 | 9.84 |
| +20%（C 在 WSL 退回 pageable） | 3.75 | 10.06 |

- 每一種情況都超過計畫的 9.0 停止線，最壞情況也超過 10.0 上限。**R083 之前需要使用者把 L1 上限調高**，建議 12.0，保留一次失敗重跑的空間。
- `lab_caps.yaml` 只能由使用者修改；調整後，指令的 `--declared-gpu-h` 要一起改（AGENTS #15）。

---

## 7. 已驗證／可能的解釋／尚未回答（AGENTS #7）

- **已驗證：**
  - R082 與 R082b 的 allocated、reserved、budget 數字（§1.1–1.2）；
  - `expandable_segments` 把碎片從約 2.1 降到 0.6 GiB；
  - 現行已經每層 checkpoint、只對 target 算 CE、一次一筆樣本（程式碼）；
  - CPU probe 中 PEFT 的 LoRA 參數是 fp32，每個 LoRA module 都存 fp32 輸入副本；
  - train 最長 27,272 token、val 最長 27,578。
- **可能的解釋：**
  - 「一層重算約 9.7 GiB」是用總量減出來的；
  - MLP 在 GPU 上約 3.26 GiB 是用 CPU probe 換算的；
  - 峰值發生在 backward 起點的那一層。
- **尚未回答：**
  - fla kernel 下 linear attention 實際存多少、backward 暫存多少；
  - 峰值落在 MLP backward 還是 attention backward（決定 D 和 E 能省多少）；
  - 3090 在 WSL 上 pinned memory 的實際可用量與搬運速度（決定 C 的吞吐損失）。
  - 這三點都要靠 E1。

---

來源：
- Chen et al. 2016, *Training Deep Nets with Sublinear Memory Cost* — https://arxiv.org/abs/1604.06174
- Korthikanti et al. 2022, *Reducing Activation Recomputation in Large Transformer Models* — https://arxiv.org/abs/2205.05198
- Bekman et al. 2025, *Arctic Long Sequence Training (ALST)* — https://arxiv.org/abs/2506.13996
- NVIDIA, *CUDA on WSL User Guide*（Known Limitations：pinned system memory）— https://docs.nvidia.com/cuda/wsl-user-guide/index.html
- PyTorch, `torch.cuda.memory.set_per_process_memory_fraction` — https://docs.pytorch.org/docs/main/generated/torch.cuda.memory.set_per_process_memory_fraction.html
