# LoRA Research Brief 01：Qwen3.5-4B 市場決策 Agent 的訓練方法

日期：2026-12-11　性質：**教學型研究簡報**，不是 Spec、不是 Ticket、不是訓練計畫。
範圍：獨立於 Persona 主線（R042-E）的 LoRA 平行研究。本文件**不修改**任何 persona、市場規則、歷史管理或 R042-E 設定，也沒有啟動任何訓練或資料生成。

標記：
- **[資料]**：本 repo 已有實驗的實測數字（R010、R011、R012、R044、R044b）
- **[程式]**：由程式碼或設定檔查證
- **[文獻]**：論文摘要層級的主張（arXiv API 已核對 ID、標題、作者，見 §9）；**沒有讀全文**
- **[估]**：由實測數字外推的粗估
- **[推論]**：我的推理，沒有直接證據

---

## 0. 一頁摘要

1. **目前最強的失敗證據在 buyer，而且是「狀態依據錯誤」（state grounding），不是格式。** B0 buyer 的 F1（格式錯誤）是 0/3，F4（重複購買）是 3/3 [資料]。R044b 顯示：拿掉歷史（C2）後，P-AB 的 regret 從 $10.06 降到 $6.67，persona 與條件的交互作用 −$3.65 [−5.96, −1.47]，CI 不含 0 [資料]。也就是說，**persona 的規則在乾淨的 context 下有作用，但在 6 回合的歷史下被蓋過了**。這是目前唯一指向「LoRA 可能有獨特價值」的實驗證據。
2. **歷史管理不能改**（規格 p.61），所以「讓模型在有干擾的歷史下仍依當前 observation 決策」只能透過 LoRA（或 thinking）。這正是 LoRA 可以做、persona 做不到的那一塊。
3. **buyer 的單步購買決策有可計算的 oracle**（R044 的 regret R 已實作）。這讓問題的一大部分從「獎勵雜訊很大的 RL」變成「有可驗證標籤的監督學習」。這是本專案和一般談判論文最大的不同，也是成本最低的切入點。
4. **seller 目前沒有失敗證據**（B0 seller 在 TA 範圍內，n 很小）[資料]。沒有證據就不該先訓練 seller。
5. **時間是硬限制**：code 截止 2026-12-20，距今 9 天。依 R012 的實測速度，一次 2,000 筆的單步 SFT 約需 5 GPU-h（3090）[估]，一個市場驗證約 45–52 分鐘 [資料]。**實際上只容得下一個 LoRA 方向 + 一次小規模驗證。**
6. **SFT 是預設起點；DPO 是第二步；GRPO 現在不建議**。理由見 §3.2–3.4 與 §5。
7. 候選方向有 6 個（§5，L6 於 2026-12-12 依交接新增），最終選擇要等 R042-E 回答 7 個問題（§5.6）。其中最關鍵的是：**persona 在自己的歷史下有沒有用**，以及 **oracle 的 regret 是否和實際市場 surplus 一致**。

---

## 1. 起點：本專案已知的事實

### 1.1 作業限制（決定了 LoRA 能做什麼）[規格][程式]

| 限制 | 對 LoRA 研究的意義 |
|---|---|
| 每個角色 1 個 LoRA，rank ≤ 32，只能掛 LM 層，不能用 DoRA | 容量上限固定；方法選擇不能依賴 DoRA 等變體 |
| 同一個 LoRA 服務 3 個 persona | LoRA 要能**接受 persona 的條件**，不能把某一個 persona 的行為烤死；或者乾脆讓 3 個 persona 都依賴同一個 LoRA 策略 |
| 推論：vLLM 0.25.1、temp 0.7、top_p 0.95、thinking 預設關閉、`qwen3_coder` parser | 訓練資料的 chat template 與 tool call 格式必須和推論完全一致；temperature 0.7 代表模型的輸出分布要夠「尖」，否則抽樣雜訊會蓋過學到的東西 |
| 歷史：最近 6 回合完整保留 + `private_state` ≤ 1,000 字元 | 訓練資料的 context 必須模擬 6 回合滑動視窗，不能用整條軌跡 |
| 每回合 8,192 output token（含 thinking） | 如果訓練長推理，可能用完預算被截斷 → `no_tool_call` |
| 引擎、規則、歷史管理都不可改 | 所有改善都必須「住在權重裡」或 persona 裡 |
| 可「從 TA LoRA 訓練或對抗 TA LoRA」，但不能直接交 TA LoRA | 蒸餾 TA 的行為是允許的；複製權重不行 |
| 訓練必須能從 zip 重現（`download.sh`、無私人憑證） | 用付費 API 產生資料時，資料本身要能被下載重現 |

### 1.2 Qwen3.5-4B 的結構（影響 target modules）[程式]

- 32 層：**24 層 linear attention（Gated DeltaNet）+ 8 層 full attention**，每 4 層一個 full attention（`config.json` 的 `layer_types`）。
- 各層可掛 LoRA 的線性層：
  - full attention 層：`self_attn.{q,k,v,o}_proj`
  - linear attention 層：`linear_attn.{in_proj_qkv, in_proj_z, out_proj}`（另有 `in_proj_a`、`in_proj_b` 兩個小投影）
  - 所有層：`mlp.{gate,up,down}_proj`
- **R012 的 adapter 沒有掛到 linear attention**（256 個 tensor = 32 層 MLP × 3 + 8 層 attention × 4，各 A/B）[資料]。
- **新查證**：TA 的 adapter（`agents/_ta/buyer/checkpoint/adapter_config.json`）的 target_modules 包含 `linear_attn.(in_proj_qkv|in_proj_z|out_proj)` [程式]。TA adapter 由同一個 vLLM 服務，**這是 vLLM 0.25.1 支援在 linear attention 層掛 LoRA 的強證據**，解答了 R012 留下的問題的一半；另一半（我方 adapter 實際載入）仍需 Gate 2 檢查。
- 含意：在負責「跨 token 混合資訊」的模組中，現行設定只調整了 8 層 full attention，佔全部 32 層的 1/4；另外 24 層 linear attention 完全沒有調整。**如果失敗是「讀 context 讀錯」，那 attention 類模組可能比 MLP 更關鍵** [推論]。這是一個需要實驗的超參數，不是結論。

### 1.3 失敗行為：已驗證 / 可能 / 未知

**已驗證 [資料]**
- buyer 不是格式問題：B0 的 F1 = 0，failed calls = 0。
- buyer 重複購買普遍：F4 3/3；浪費的現金排序與 surplus 排序完全相反；加回浪費後接近 TA 錨點。
- 單步重播（R044）：persona 對動作的影響約等於取樣雜訊（同 persona 3 次取樣一致率 0.53–0.58）；所有 persona 的 D（買了不在 `utility_of_next_unit` 的商品）約 0.24–0.26。
- R044b：
  - **C2（沒有歷史）下 D 大降**：B0 0.263 → 0.111，P-AB 0.249 → 0.089。
  - **C2 下 persona 才拉開差距**：P-AB 的 R $6.67、P-AB′ $6.72，B0 $11.06；交互作用 A4（P-AB, C2）R −3.65 [−5.96, −1.47]。
  - **但 B0 在 C2 下大量等待**：W 0.033 → 0.517。沒有歷史時，未經指示的模型變得不敢買。
  - **C3（歷史 observation 換成佔位字串）讓 V 下降約 0.15**、不在 board 的購買上升約 0.10：歷史 observation 同時提供了「格式與狀態示範」與「過期資訊」。
  - **C1（清空歷史推理文字）**：P-AB 的 D −0.184 [−0.352, −0.026]，但 R_excl_dup 上升；只有 32 回合，檢定力低。
- seller B0 幾乎沒有自動標出的失敗（只有 F2 1/3），分數在 TA 範圍內；每個複本 n = 1。

**可能的解釋（未驗證）**
- 4B 模型在 thinking 關閉時，傾向延續歷史中的動作模式（「上次買 P22，這次也買 P22」），而不是重新讀當前的 `utility_of_next_unit`。這和「LLM 容易被無關 context 干擾」的文獻一致（Shi et al. 2023 [文獻]），但我們只在**別人的歷史**下觀察到。
- 成交通知（「你買了 1 × Pxx」）可能誘發重複購買（有此通知時陷阱商品被買機率 0.179 vs 0.050，描述性）。

**未知（R042-E 可能回答）**
- 在**自己的**歷史下，persona 是否有效？干擾是否同樣嚴重？
- oracle 的單步 regret 與市場的實際 surplus 是否一致？
- 在真實市場中，搶購失敗（`no_stock`）佔損失多少？這部分 LoRA 很難修。

### 1.4 Persona 主線交接（第一批，2026-12-12）

來源：`docs/research/PERSONA_TO_LORA_HANDOFF.md`（commit a202c9a，計畫 §14.9，使用者核准）。以下是會改變本文件結論的部分；細節以交接文件為準。

**必須遵守：held-out**
- `runs/R045b`（P-AB，E1 seed 0，3 個市場，263 個 focal 決策）**整份保留為 LoRA 的 held-out**。不得用於訓練、資料篩選、超參數或 checkpoint 選擇，只在最後評估時讀取。
- R045a、R011 已被 persona 主線用來選 persona，**不能**當 LoRA 的 held-out，但可以作為訓練資料來源。
- E2、E3、H1–H3 的既有限制不變。

**市場自產歷史下的失敗（補充 §1.3）[資料]**
- **大量重買**：tick 2 以 qty > 1 買便宜商品，之後整場維持。B0 12 個 agent-market 中有 3 個，P-AB 0/9。
- **抄舊效用值**：買了已不在 `utility_of_next_unit` 的商品，而推理文字仍寫該商品的舊效用（P-AB 69%、B0 52%）。這是**在自己的歷史下**觀察到的干擾，回答了 §1.3 的一部分「未知」：干擾不只來自別人的歷史。
- **缺貨重試**：P-AB 在一個市場中 29 次購買嘗試有 17 次 `no_stock`。
- **token 預算耗盡**：P-AB 每次輸出 901–1202 token，有 6 次因回合預算用完被強制 wait。

**對本文件的修正**
- **oracle 的盲點**：缺貨失敗的購買若選到最佳淨值商品，regret 記為 0 → oracle 會偏好搶熱門商品。用 oracle 當老師（L1–L5）時，這個偏差會被直接學進權重。缺貨感知的標籤**尚未定義**。
- **P-AB 的完整策略不是驗證過的訓練目標**（市場 surplus +0.9／−50.8／+176.7）。L2 不能直接以 P-AB 的輸出為標籤。
- **長推理的代價已實測**：支持 §3.10 的風險 1；L5 的推理必須極短。
- 新文獻線索：Wan et al. 2026「conversational inertia」（§5 的 L6）。

### 1.5 Persona 主線交接（第二批，2026-12-12）：R046 結果，persona 方向轉 LoRA

來源：交接文件 §6–§8（commit c9c86e6、d7ea313）、計畫 §14.11。**使用者決定 persona 方向不再上市場，轉向 LoRA。** R046 只讀 R011 與 R045a；R045b 仍未被讀取，繼續是 held-out。原始資料已於 2026-12-12 帶回本機（`runs/R046/`）：`sync unpack` 的 checksum 通過；`selection.jsonl` 的 sha256 = `65247e88…27e2`，與交接文件一致；以 `replay46 analyze` 在本機獨立重算（只讀 R011、R045a，未讀 R045b，並由原始來源重新推導 context 選擇），`summary.json` 與實驗室版本完全相同，`summary.md` 只差換行字元。**以下數字已在本機驗證。**

**已驗證（離線重播，歷史固定為記錄的歷史）[資料]**
- **prompt 指示只在乾淨歷史有效**：要求 qty = 1 的指示（B0-q1）在 tick 2（歷史中還沒有購買）把 qty > 1 從 0.446 降到 0.042；但在已經有大量重買示範的 context 中完全無效（0.794 → 0.822）。
- 「忽略歷史」的指示（P-ignore）與「簡短輸出」的指示（P-terse）對 D 都沒有效果（CI 含 0）。
- **清空自己的推理（S1，不可部署）**：D −0.086 [−0.147, −0.027]，但 **V −0.072 [−0.114, −0.030]**，輸出 token 528 → 97。
- S0 的 stale-copy rate 0.175（描述性）。

**對本文件的修正**
- **§5.6 的前提改變**：原本等 R042-E 的市場結果；persona 不再上市場，所以 Q1（persona 在自己的歷史下是否有效）已由離線重播給出方向：**指示壓不過歷史中的示範**。Q2–Q7 不會由 persona 主線回答，要由 LoRA 自己的 pilot 回答。
- **L1 的訓練資料必須以「含錯誤示範的 context」為主**（大量重買、stale 推理），只在乾淨 context 上訓練，正好會重現 q1 的失敗模式。資料來源只能是 R011、R045a（及新生成），**不可以是 R045b**。
- **L2 的價值下降**：它依賴「persona 的規則有用」，而 R046 顯示規則在有示範的歷史下執行不出來；L2 只能和 L1 一起做，不能單獨做。
- **L5 的證據變弱**：P-terse 只把輸出從 528 token 縮到 508，D 不變；可見的推理長度不容易用指示壓下來，必須靠訓練目標本身就短。
- **D 與 V 有取捨**：S1 降低 D 的同時也降低 V。任何 LoRA 評估都必須同時報 V、W，不能只看 D、R。
- **L6 有了直接可用的材料**：`runs/R046/generations.jsonl`（2,460 筆）提供「同一 context、不同條件」的生成；S1 的正確呼叫可作為 chosen 的候選，但要先排除 V 錯誤的樣本。
- **qty = 1 在 E1 永遠正確，但評分經濟是否相同未知**：如果把 qty = 1 烤進 LoRA，在多件有效用的經濟中會少買。這是一個需要記錄的假設。

---

## 2. LoRA 在本專案能解決什麼、不能解決什麼

先建立一個判斷框架：**LoRA 改的是「給定 context 時輸出的機率分布」**。它不能增加 context 裡沒有的資訊，也不能改變環境。

| 問題類型 | 例子 | LoRA 能否解決 | 理由 |
|---|---|---|---|
| 知道規則但沒照做（遵循度） | 有 `utility_of_next_unit` 卻買不在表上的商品 | **能，最適合** | 資訊在 context 中；錯在「注意力放在哪、輸出偏向哪」，這是權重可以改的 |
| 被歷史干擾（state grounding） | R044b 的 C0 vs C2 | **能，但資料必須含干擾** | 要在「有歷史」的 context 上訓練正確動作；只在乾淨 context 訓練不會學到抗干擾 |
| 多候選的計算（task prioritization） | 13 個可買候選中選淨賺最大者 | **部分** | 4B 在 thinking off 下做 13 項比較很吃力；LoRA 可以學「近似排序」或學短推理，但不保證精確 |
| 格式 | tool call JSON 錯誤 | 能，但**目前不是瓶頸** | F1 = 0 |
| 不知道的策略知識 | 低品級要打低評、品質折扣 | 能（但 persona 更便宜） | persona 能做的事不需要 LoRA |
| 環境機制 | 同一回合被別人搶走（`no_stock`） | **基本不能** | 是隨機順序與競爭的結果；最多學「避開熱門商品」，證據不足 |
| 對手行為與市場動態 | 期末 TA 與同學是誰 | **不能預先知道** | 過度針對已發布 TA 訓練會過擬合（§3.12） |
| 長期規劃（跨回合的預算分配） | 先買高價值的，還是等降價 | 理論上能，但**沒有可靠標籤** | 需要市場層級的獎勵 → 雜訊大、成本高 |

**本專案的關鍵分界**：
- persona 能表達的「規則」→ 先用 persona（成本 0 GPU）。
- persona 寫了但模型**做不到**的 → LoRA 的機會。R044b 的 A4 交互作用正好是這種情況的證據：**規則有用，但在歷史干擾下執行不出來**。

---

## 3. 方法逐項解析

每一項都依同一個格式：原理 → 解決的問題 → 適用條件 → 與本專案的關聯 → 所需資料 → 實作難度 → GPU 成本 → 已知限制 → 研究證據。

GPU 成本的基準 [資料]：
- 訓練：R012 在 3090 上約 **1,600 token/s**，峰值 16 GB（bf16、gradient checkpointing、max_len 16k）。
- 生成：R044 平均輸入 **15.5k token**，prefill 約 **5,200 token/s**；1,500 次單步生成約 1.6 GPU-h（含啟動）。
- 市場：每個市場 **44–52 分鐘**。

### 3.1 LoRA 與 QLoRA

**原理**
- 凍結原始權重 W₀，只學一個低秩修正：W = W₀ + (α/r)·B·A。A 是 r × k、B 是 d × r，B 初始化為 0，所以訓練開始時模型等於 base model（Hu et al. 2021 [文獻]）。
- 可訓練參數從 d·k 降到 r·(d + k)。r ≤ 32 是作業規定。
- α/r 是縮放係數：rank 改變時，若 α 不跟著調，等效學習率會改變。rsLoRA 主張用 α/√r 讓不同 rank 的學習動態穩定（Kalajdzievski 2023 [文獻]）。
- **QLoRA**：把凍結的 base 量化成 4-bit（NF4），LoRA 仍用 16-bit 訓練；省記憶體，代價是速度較慢、有量化誤差（Dettmers et al. 2023 [文獻]）。推論時 adapter 掛在 bf16 base 上，與訓練時的 4-bit base 有微小落差。

**解決的問題**：用很少的參數與記憶體改變模型行為；換 adapter 即可切換角色（vLLM 多 LoRA 服務就是靠這點）。

**適用條件**：目標行為與 base model 的能力「距離不遠」（調整而非重建能力）。

**與本專案的關聯**
- 作業強制使用 LoRA，所以問題不是「要不要 LoRA」，而是「LoRA 掛哪裡、多大、學什麼」。
- **LoRA 學得少、忘得少**：在數學與程式的大規模訓練中 LoRA 不如全參數微調，但更能保留原本能力與輸出多樣性；全參數微調學到的修正 rank 比一般 LoRA 高 10–100 倍（Biderman et al. 2024 [文獻]）。對我們是**好消息**：我們要的是「小幅校正 buyer 的決策習慣」，不是學新領域。
- **QLoRA 目前不需要**：3090 上 bf16 峰值 16 GB < 24 GB [資料]。只有在 Colab 拿到 16 GB 的 T4 或需要更長 context 時才考慮；且 Qwen3.5 的 linear attention kernel（fla、causal-conv1d）與 bitsandbytes 的相容性**未驗證**。

**所需資料**：不適用（是參數化方式，不是訓練目標）。
**實作難度**：低（`training/sft/` 已有可用 pipeline [程式]）。
**GPU 成本**：由訓練目標決定，見後各項。
**已知限制**：容量有限；超參數敏感（§3.13）；rank 32 上限下無法學太多新知識。
**研究證據**：Hu 2021、Dettmers 2023、Biderman 2024、Kalajdzievski 2023、Laskar 2026（LoRA 在 tool-calling 上優於全參數，較能保留預訓練的 agent 行為 [文獻]）。

### 3.2 SFT（監督式微調／行為複製）

**原理**
- 給定 context x 與目標輸出 y，最大化 log p_θ(y | x)，只在 y 的 token 上算 loss（loss mask）。
- 本質是**模仿**：模型學的是「資料裡的人在這個情境下會怎麼做」，不是「什麼做法最好」。資料好，模型就好；資料有系統性錯誤，模型照學。

**解決的問題**：把一個已知的好行為（專家、規則、篩選後的樣本）搬進權重。

**適用條件**：有足夠好、且與部署情境**分布一致**的示範資料。

**與本專案的關聯**
- 官方資料 2,299 條有明顯分布落差（12 vs 24 商品、多件遞減價值 vs 只有第 1 件有價值、預算 $150 vs $517）[資料 R002]。**用官方資料直接 SFT，buyer 可能學到「買多件」**，這正好是我們要修的錯誤（計畫 H2）。
- buyer 單步決策有 oracle（R044 的定義）→ 可以**生成正確標籤**而不是模仿別人。這讓 SFT 從「行為複製」升級為「oracle 蒸餾」（§3.7）。
- 最大的陷阱是 **exposure bias（曝光偏差）**：只在專家的乾淨歷史上訓練，部署時模型看到的是**自己**犯過錯的歷史 → 分布不同 → 錯誤累積。對策是 DAgger 式資料（§3.8）。

**所需資料**：(context, 正確動作) 對。context 必須是 6 回合滑動視窗格式，含 system prompt、persona、tool 定義。
**實作難度**：低–中。pipeline 已存在 [程式]；主要工作在資料。
**GPU 成本 [估]**：每筆單步樣本約 15k token → 3090 約 10 秒。1,000 筆 ≈ 2.7 h，2,000 筆 ≈ 5.4 h（1 epoch）。
- 注意：滑動視窗讓相鄰回合的 context **不是前綴關係**（新回合會丟掉最舊一回合），所以不能把整條軌跡打包成一個序列共用計算；每個目標回合都要付一次完整 context 的代價。
**已知限制**：上限是資料的品質；複製資料的偏差；學到的可能是表面模式（例如「看到成交通知就不買」）而不是規則。
**研究證據**：FireAct（Chen 2023 [文獻]：GPT-4 產生的 500 條軌跡微調 Llama2-7B，多樣軌跡更好）、AgentTuning（Zeng 2023 [文獻]：agent 軌跡混合一般指令資料，保留通用能力）、Agent-FLAN（Chen 2024 [文獻]：格式與推理分開設計、加負樣本）、Laskar 2026 [文獻]：Qwen3 0.6B–32B 上 LoRA SFT 在分布內 18 個設定中贏 15 個。**這些都是單人、可驗證任務；沒有一篇是多人對抗市場。**

### 3.3 DPO（Direct Preference Optimization）與 KTO

**原理**
- 給同一個 context x 一對輸出：好的 y_w、壞的 y_l。損失：
  `−log σ( β·[ log π_θ(y_w|x)/π_ref(y_w|x) − log π_θ(y_l|x)/π_ref(y_l|x) ] )`
- 直覺：**相對於參考模型**，提高好輸出的機率、壓低壞輸出的機率。β 控制能偏離參考模型多遠。數學上等價於「隱式獎勵模型 + KL 約束的 RL」，但不需要線上取樣（Rafailov et al. 2023 [文獻]）。
- **KTO**：不需要成對，只需要「這個輸出好／不好」的單一標籤，以展望理論的效用函數訓練（Ethayarajh et al. 2024 [文獻]）。

**解決的問題**：SFT 只告訴模型「該做什麼」，DPO 還告訴模型「**不該做什麼**」。對「模型已經會、但常做錯某種特定動作」特別合適。

**適用條件**：有可靠的好壞判準；好壞對要**在同一個 context 下**比較（否則差異可能來自 context 而不是動作）。

**與本專案的關聯**
- 「重複購買」是非常具體的壞動作。step-level 的配對很自然：同一個 observation 下，y_w = oracle 動作，y_l = 模型自己抽樣出的重複購買。這就是 ETO 的做法（從自己的失敗建立對比對，再用 DPO 訓練；Song et al. 2024 [文獻]）。
- R044 的資料本身就有現成的負樣本：1,500 筆生成中約 25% 是 D 類錯誤 [資料]。
- **不建議用市場層級的 profit 排序做配對**：不同市場、不同對手的 profit 不可比；雜訊會淹沒訊號（TECHNIQUE_CATALOG T3.3 已指出）。

**所需資料**：數百到數千個 (x, y_w, y_l)。負樣本最好來自**目前要修的模型自己的輸出**（on-policy），因為 DPO 壓低的是「模型實際會產生的」錯誤。
**實作難度**：中。TRL 有 `DPOTrainer`；需要參考模型（可用「LoRA 關閉」的 base 當參考，不需第二份權重）。
**GPU 成本 [估]**：每對要算 chosen + rejected 兩條序列（context 相同、各約 15k）→ 約 SFT 的 2–2.5 倍；參考模型的 logprob 可預先計算。1,000 對 ≈ 6 h（3090）。
**已知限制**
- 常見現象：DPO 可能同時壓低 chosen 與 rejected 的絕對機率，只拉大兩者差距；β 太小會偏離太遠。一般建議**先 SFT 再 DPO**。
- 只有一個 token 不同（例如 `product_id`）的配對，梯度集中在極少 token 上；效果穩定性未知 [推論]。
**研究證據**：Rafailov 2023、Ethayarajh 2024、Song 2024（ETO，在三個 agent 任務上優於只用成功軌跡的 SFT [文獻]）。**沒有在多人市場的證據。**

### 3.4 GRPO（Group Relative Policy Optimization）

**原理**
- 對同一個 prompt 取樣 G 個輸出，各自得到獎勵 r₁…r_G；優勢 = (r_i − 群組平均) / 群組標準差。用 PPO 式的裁切目標提高「優於群組平均」的輸出機率，並加 KL 懲罰。**不需要 critic（價值網路）**，以群組平均當基準線（Shao et al. 2024，DeepSeekMath [文獻]；DeepSeek-R1 用它在可驗證獎勵上訓練推理 [文獻]）。

**解決的問題**：沒有示範資料、只有獎勵函數時，讓模型自己探索出更好的行為；可能找到資料裡沒有的策略。

**適用條件**
1. 獎勵**可驗證且低雜訊**；
2. 模型已經「偶爾做對」（否則群組內獎勵全部一樣，優勢為 0，沒有梯度）；
3. 取樣便宜。

**與本專案的關聯**
- **市場層級的 GRPO 不可行**：一次 rollout 是一整個市場（45–52 分鐘），獎勵受對手、隨機順序、運氣影響很大 [資料]。RAGEN 指出多輪 agent RL 會出現「Echo Trap」（獎勵變異驟降、梯度尖峰），沒有細緻的獎勵時推理難以出現 [文獻]。
- **單步 GRPO 理論上可行**：buyer 的單步決策有 oracle 獎勵（−regret），可以把每個 observation 當成一個 contextual bandit。這是本專案的特殊機會 [推論]。
- 但：每個 prompt 15k token × G = 8 次反向傳播；vLLM 生成與訓練要同時放進 24 GB → 3090 很緊；9 天內不實際。
- Laskar 2026：tool-calling 上 GRPO 在分布內不如 SFT；跨資料集平均只贏不到 1 分；SFT→GRPO 很少最強 [文獻]。

**所需資料**：只需 prompt（observation）與獎勵函數；不需要示範。
**實作難度**：高（TRL `GRPOTrainer` + vLLM colocate；Qwen3.5 的 linear attention 在生成端的支援要另外驗證）。
**GPU 成本 [估]**：單步 GRPO 每個 prompt ≈ 8 × SFT 單筆 ≈ 80 秒（3090）；500 個 prompt ≈ 11 h，還不含生成。市場層級：不可估，遠超預算。
**已知限制**：reward hacking（模型學會鑽 oracle 的漏洞，例如永遠 `wait` 讓 regret 不會太大）；單步 oracle 是**近視**的（忽略後續回合）。
**研究證據**：Shao 2024、DeepSeek-AI 2025、Qian 2025（ToolRL：分項獎勵設計 [文獻]）、Wang 2025（RAGEN [文獻]）、Laskar 2026（偏負面 [文獻]）。

### 3.5 Tool Calling 與 Agent Trajectory Fine-tuning

**原理**：把 agent 的每一步（observation → 思考 → tool call → 結果）轉成對話格式訓練。重點不在演算法，而在**格式一致性**：
- 必須用 Qwen3.5 原始 chat template 渲染，tool call 要轉成 `qwen3_coder` parser 能解析的格式（官方資料是 OpenAI 結構化格式，需要轉換 [資料 R002]）。
- thinking off 時，template 在 assistant 回合前會放什麼（空的 think 區塊或不放）必須與推論一致 → R012 的 **Gate 1 prefix 檢查**就是在驗證這件事 [程式]。

**解決的問題**：格式錯誤、不會用某個工具（例如從不用 `accept_offer`、`private_state` 使用率 0%）。

**與本專案的關聯**：格式**不是瓶頸**（F1 = 0）。但每一個訓練方向都依賴這一層正確；一旦 template 錯位，模型會學到錯的分隔符號，推論時格式反而壞掉。**R012 已證明 pipeline 可行，這是資產。**
另一個值得注意的點：B0 buyer 30/30 回合都是 `buy_listed`、從不用 `private_state` [資料]。行為多樣性很低 → 若只用 B0 的輸出做訓練資料，工具分布會很偏。

**所需資料／難度／成本**：同 §3.2。
**已知限制**：Agent-FLAN 指出把「格式」和「推理」混在同一份資料中，模型會過擬合格式 [文獻]。
**研究證據**：FireAct、AgentTuning、Agent-FLAN、Laskar 2026 [文獻]；τ-bench 提供多輪 tool-agent 評估的設計參考（Yao et al. 2024 [文獻]）。

### 3.6 State Grounding 與 Task Prioritization 的訓練

這兩個名詞在本專案的具體意義：
- **State grounding**：決策要依據「**當前** observation 的狀態」（`utility_of_next_unit`、board、cash），而不是歷史裡的舊狀態或別人的推理。
- **Task prioritization**：在多個可行動作中選對的那一個（13 個候選中選淨賺最高的；或先用有限的 30 次行動處理最有價值的事）。

**原理（如何用訓練改善）**
1. **干擾下的正確示範**：在「含有誤導性歷史」的 context 上，給出依當前狀態算出的正確動作。模型被迫學會「歷史 ≠ 當前狀態」。這是 Yoran et al. 2023 的核心手法：訓練時混入相關與不相關的 context，約 1,000 筆就能讓模型對不相關 context 穩健，同時保持相關時的表現 [文獻]。
2. **反事實資料增強**：同一個 observation，替換歷史的內容（例如讓歷史中買過的商品仍出現在 board 上），標籤不變 → 教模型標籤只取決於當前狀態 [推論]。
3. **排序監督**：目標動作 = 依某個排序規則選出的最佳動作；可加一段極短的「候選清單 → 選擇」推理（§3.10）。

**解決的問題**：R044b 量到的那個問題（D 在有歷史時 0.25，沒有歷史時 0.09–0.11）。

**適用條件**：
- 當前 observation 確實含有決策所需的**全部**資訊（R044b §11.6.2 第 5 題已回答：是 [資料]）。
- 有可靠的「正確動作」定義（oracle）。

**與本專案的關聯**：**這是目前證據最強的 LoRA 方向。** 但要注意 C2 的副作用：B0 在沒有歷史時 W（錯誤等待）從 0.03 升到 0.52 [資料]。所以訓練資料必須同時教「該買時要買」，不能只教「不要重複買」——否則模型可能學到「不確定就 wait」。

**所需資料**：數百到 2,000 筆 (含歷史的 context, oracle 動作)；正負例平衡（該買、該等、陷阱商品存在時的正確選擇）。
**實作難度**：中（oracle 已存在；需要寫資料建構與品質檢查）。
**GPU 成本 [估]**：同 SFT：1,000 筆 ≈ 2.7 h，2,000 筆 ≈ 5.4 h（3090）。
**已知限制**
- oracle 是**單步、近視**的：不考慮價格之後會不會降、別人會不會先搶、預算該留給後面的高價值商品。若真實市場中近視策略不好，學得越像 oracle 越糟（→ §5.6 的 Q2）。
- 歷史的來源：用 R011 的 B0／TA 歷史（別人的）與部署時「自己的歷史」分布不同。
**研究證據**：Shi et al. 2023（LLM 易被無關 context 干擾 [文獻]）；Yoran et al. 2023（以混合 context 微調可獲得穩健性 [文獻]）；Liu et al. 2023（長 context 中，資訊位置影響使用效果 [文獻]）。**都是 QA／RAG 任務；在 agent 歷史上是類比證據。**

### 3.7 Teacher Model Distillation

**原理**：讓一個較強的「老師」產生輸出，學生用 SFT（或 KL 對齊）模仿。老師不一定是 LLM。

**本專案可用的老師（重要的取捨）**

| 老師 | 優點 | 缺點 | 規則／成本 |
|---|---|---|---|
| **程式化 oracle**（R044 的單步最佳動作） | 免費、精確、可驗證、可無限生成 | 近視；只涵蓋 buyer 的購買決策；不會寫 message、不會談判 | 0 GPU（CPU 標籤） |
| 引擎內建 7 個腳本策略（`policies.py`） | 已存在、可跑完整市場 | 分數未知；需要先測它們對 TA 的表現 | 生成需要跑市場 |
| TA LoRA（thinking on） | 允許蒸餾（規格 p.61） | TA buyer 自己 F4 也有 86% [資料]；是弱老師；期末 TA 不同 | 生成成本 = 推論 |
| 強 API 模型（GPT/Claude 級） | 推理強、會寫 message | **付費，需使用者另外同意（D4）**；資料要能重現；老師的錯誤也會被學 | 金錢成本 |
| 自己 + 篩選（§3.8） | 輸出分布貼近學生 | 上限受學生能力限制 | 生成成本 |

**解決的問題**：學生自己產生不出好行為時，提供好行為的來源。

**與本專案的關聯**：buyer 的購買決策 → **oracle 老師最划算**。seller 定價、談判訊息 → 沒有 oracle，只能靠腳本、TA 或 API 老師，而且目前**沒有證據**顯示 seller 需要改善。
一個值得了解的機制：**用模型自己產生的文字訓練，遺忘較少**。Wu et al. 2025 發現 LLM 產生的資料比人寫的標準答案更能保留非目標任務的能力，原因是前者的高困惑度 token 較少 [文獻]（本課程投影片 p.65 也引用了這篇）。含意：如果目標動作的「寫法」是 base model 自然會寫的形式（例如 base 慣用的 tool call 格式、短句），遺忘風險較低；硬塞一個 base 不習慣的推理模板，代價較高 [推論]。

**所需資料／成本**：見表。
**已知限制**：學生上限 ≈ 老師；老師的系統性錯誤會被複製。
**研究證據**：FireAct（GPT-4 老師 [文獻]）；Xia et al. 2024 的 OG-Narrator（程式決定價格、LLM 負責措辭，buyer 成交率大幅提升 [文獻]）——它在推論時外掛程式，**本作業不能外掛**，但「把程式化決策蒸餾進權重」是它的自然延伸 [推論]。

### 3.8 Expert Demonstration 與 Synthetic Training Data

**三種主要做法**

1. **離線專家示範**：在固定的狀態集合上標註專家動作。簡單，但只涵蓋專家會走到的狀態。
2. **Rejection sampling／RFT／ReST-EM／STaR**：讓模型對同一個問題取樣多次，用驗證器保留正確的，再拿去 SFT；可迭代數輪。
   - STaR：只保留導出正確答案的推理 [文獻]；
   - RFT：取樣越多、去重後的不同正確路徑越多，效果越好 [文獻]；
   - ReST-EM：取樣 → 二元回饋過濾 → 微調，重複幾輪，超過只用人類資料 [文獻]（幾輪後收益遞減）。
3. **DAgger（資料聚合）**：用**目前的學生**跑環境，收集學生實際會走到的狀態，請專家在這些狀態上標註正確動作，加入資料再訓練。理論上解決 exposure bias：誤差從隨時間平方成長降到線性（Ross et al. 2011 [文獻]）。

**與本專案的關聯**
- RFT 在本專案的**正確用法**是「單步、用 oracle 當驗證器」：從 R044 那樣的單步生成中，保留 regret ≈ 0 的輸出。這和「用整場市場的 profit 篩選軌跡」完全不同——後者雜訊太大。
- DAgger 正好對應 R044b 的核心問題：**模型在自己的歷史下會怎樣，只能靠自己跑才知道**。第一版 LoRA 跑幾個市場 → 用 oracle 重新標註它在市場中看到的 observation → 再訓練。
- 合成資料的另一個來源：**自生成的 item 清單（E2、E3 的程序）**可產生新的市場，避免只在 E1 上訓練。

**所需資料**：RFT 每個狀態取樣 k 次（k = 4–8），保留率視模型能力；DAgger 每輪需要至少 1–2 個市場的學生軌跡。
**實作難度**：RFT 中（生成 + 篩選腳本，R044 的程式可重用）；DAgger 中–高（需要多輪循環）。
**GPU 成本 [估]**：RFT 生成 1,000 個狀態 × k = 4 ≈ 2.7 GPU-h（以 R044 速率），再加 SFT；DAgger 每輪 ≈ 1–2 個市場（1–2 h）+ 標註（CPU）+ 再訓練。
**已知限制**：RFT 只保留模型本來就做得出來的行為（如果模型 75% 正確，資料就是那 75%，難的狀態反而被篩掉 → 需要重新加權困難狀態）；DAgger 需要能在任意狀態查詢專家——oracle 剛好可以。
**研究證據**：Zelikman 2022（STaR）、Yuan 2023（RFT）、Singh 2023（ReST-EM）、Ross 2011（DAgger）[文獻]。

### 3.9 多輪歷史上下文下的訓練資料設計

這是本專案最容易做錯、也最關鍵的部分。

**原則 1：訓練 context = 部署 context。**
- 部署時：system（規則 + persona + situation）+ 最近 6 回合（observation → assistant → tool result）+ 當前 observation。
- 官方資料是 12 回合視窗、整條軌跡 [資料]。直接拿來訓練，模型學到的是「看得到 12 回合」的行為。

**原則 2：歷史裡的 assistant 內容會成為下一回合的輸入。**
- 如果訓練目標裡有推理文字，部署時這些文字會出現在之後 6 回合的歷史中；R044 發現「歷史中的推理文字」與錯誤購買有關（0.095 vs 0.046，描述性）[資料]，C1 清空推理文字後 P-AB 的 D 下降 [資料]。
- 含意：**訓練目標的格式決定了未來的歷史長什麼樣**。短、正確、依當前狀態的輸出 → 未來的歷史比較乾淨，可能自然減少干擾 [推論]。

**原則 3：歷史的來源決定學生學到什麼。**

| 歷史來源 | 優點 | 風險 |
|---|---|---|
| 別人的歷史（R011 的 B0／TA） | 已有、多樣 | 與部署分布不同；TA 的歷史有 thinking 但不顯示 |
| 專家（oracle）自己的歷史 | 乾淨 | 部署時學生的歷史有錯 → exposure bias |
| 學生自己的歷史（DAgger） | 最接近部署 | 需要先有一版學生；需要跑市場 |
| 刻意加入的干擾歷史（增強） | 直接訓練抗干擾 | 增強方式不真實時，學到的是假特徵 |

**原則 4：loss 只算當前回合。** 歷史中的 assistant 回合不算 loss（它們可能是錯的，例如 B0 的重複購買）。

**原則 5：`private_state` 是唯一跨視窗的記憶。** 目前 B0 使用率 0%、TA 97–100% [資料]；但 R044 發現歷史中的 `private_state` 也是無效購買的來源之一（0.60）[資料]。要不要訓練 `private_state` 的寫法，是一個獨立的研究問題，目前證據不足。

### 3.10 Reasoning Trace 的品質與訓練價值

**兩個不同的東西要分開**
- **thinking 模式**（`reasoning: on`）：模型在 `<think>` 中推理，計入 8,192 token/回合的預算。TA 開著 [程式]。
- **可見的短推理**：thinking 關閉時，assistant 在 tool call 前寫的文字。會進入歷史。

**原理**：推理讓模型在輸出動作前「把計算寫出來」，對多步比較（13 個候選）有幫助（ReAct：交錯推理與行動 [文獻]）。但推理的品質決定一切：錯誤的推理會讓模型很有自信地做錯；STaR 只保留導出正確答案的推理，就是為了品質控制 [文獻]。

**與本專案的關聯**
- 優點：buyer 的選擇是計算（價值 − 價格，再排序），寫出來可能比「直覺」準。
- 風險 1：預算。每回合 8,192 token 要分給 6 個 turn，平均約 1,300 token/turn；長推理會被截斷 → `no_tool_call` [程式]。
- 風險 2：歷史干擾。推理文字留在歷史中，R044 的描述性資料顯示它和錯誤有關 [資料]。
- 風險 3：「看起來合理但不忠實」的推理——寫的理由和實際動作無關 [推論]。

**可行的折衷** [推論]：oracle 生成的**極短、模板化**推理（例如「需要的：P03 $15、P22 $9；可買：P03 @ $8 → +7、P22 @ $6 → +3；買 P03」），可被程式驗證每一個數字。是否比「無推理、直接動作」好，**是一個需要 pilot 的問題**，不是結論。

### 3.11 Training Dataset Quality Control

**本專案應該檢查的項目**（依失敗代價排序）

| 檢查 | 方法 | 為什麼重要 |
|---|---|---|
| template／tokenization 一致 | R012 的 Gate 1 prefix 檢查 | 錯位 = 學到錯的格式，全部白費 |
| 目標可解析 | 用推論時同一個 `qwen3_coder` parser 解析每一筆目標 | 不能解析的目標會教模型輸出無效 call |
| 標籤正確 | 用 oracle 重算每一筆（商品在 `utility_of_next_unit`、在 board、可負擔、qty = 1） | 錯的標籤比沒有標籤更糟 |
| loss mask 正確 | 抽查只有當前回合的 assistant token 有 loss | 否則會學到歷史中的錯誤 |
| 動作分布 | 統計 buy／wait／accept_offer／review 的比例 | R044 中只有 11/100 個「應該等」的狀態 → 模型可能學不會等；反過來 C2 的 B0 太常等 |
| 困難樣本比例 | 陷阱商品（在 board、不在 `utility_of_next_unit`）存在的狀態佔多少 | 這是要修的核心錯誤；比例太低學不到 |
| 去重 | 依 (observation hash, 動作) 去重 | 同一狀態重複出現會過度加權 |
| 分割單位 | **以市場（或 economy）為單位**切 train/val，不是以回合 | 相鄰回合高度相關，以回合切會讓 val 分數虛高 |
| 長度 | 檢查是否超過 max_len 被截斷 | 被截斷的 context 少了當前 observation = 標籤錯 |
| 品質商品 | `quality_varies` 商品的處理與 D6 一致 | 否則老師和 persona 的規則不一致 |

### 3.12 Evaluation Overfitting 與 Data Leakage

**本專案特有的洩漏路徑**

| 路徑 | 例子 | 對策 |
|---|---|---|
| 同一 economy 既訓練又評估 | 用 E1 的 R011 observation 訓練，再用 E1 評估 | 訓練用 E1（或新生成的清單），確認用 E2、E3；H1–H3 holdout 不碰（AGENTS.md #10） |
| 用同一個指標選模型又報告 | 用 R044 的 regret R 選 checkpoint，再用 R 報告效果 | R 用於開發；**主判定用市場 surplus** |
| 訓練標籤 = 評估指標（Goodhart） | 用 oracle 產生標籤，再用 oracle regret 評估 → 必然變好 | 這只證明「學會模仿 oracle」，不證明市場變好；必須有市場評估 |
| 對手過擬合 | 用已發布 TA 的行為產生資料，再對已發布 TA 評估 | 期末 TA 不同（FAQ）；加入腳本對手做穩健性抽查 |
| 重複使用 holdout | 每次改版都看 H1–H3 | holdout 只在最後一次使用 |
| 用 persona 選擇過的資料當 held-out | R011、R045a 已被 persona 主線用來選 persona | LoRA 的 held-out 是 `runs/R045b`（§1.4），只在最後評估讀取 |
| 相鄰回合洩漏 | 以回合為單位切 train/val | 以市場為單位切（§3.11） |
| 事後選擇 | 看完結果才決定用哪個 checkpoint、哪個指標 | 事前登記（本專案的既有慣例） |

**統計面**：B0 buyer 的複本 SD 約 $114 [資料]；buyer 錨點間距可能只有 $2–15 [資料]。LoRA 的市場效果若只有 $20，需要的市場數遠超 9 天能跑的量（BASELINE_REPORT §5.2 估 buyer 偵測 $30 需約 110 個 block）。**含意：LoRA 的效果驗證必須以低變異的機制指標（M_dup、D、R）為主，市場 surplus 只能確認方向。** 這是一個需要使用者決定的評估策略問題。

### 3.13 LoRA Rank、Target Modules 與訓練超參數

**證據優先順序**：課程投影片 p.65 引用的 Lee et al. 2026 系統性重評 9 種 LoRA 變體：**學習率調好之後，各方法差距在 1–2% 內**，vanilla LoRA 仍是有力基準 [文獻]。含意：**先調學習率，再想變體**。

| 超參數 | 目前（R012） | 依據與建議方向 |
|---|---|---|
| rank r | 16 | 上限 32。窄任務（修正一種決策錯誤）r = 16 通常足夠 [推論]；Biderman 2024：低 rank 學得少但忘得少 [文獻] |
| α | 32（α/r = 2） | 改 rank 時要同時改 α，否則等效學習率改變；rsLoRA 的 α/√r 可減少這個耦合 [文獻] |
| learning rate | 1e-4 | **最重要的超參數**（Lee 2026 [文獻]）；LoRA 常見範圍 1e-4 至 3e-4 量級；應在 pilot 中至少試 2–3 個值。LoRA+ 主張 B 矩陣用較大學習率 [文獻] |
| target modules | MLP + 8 層 full attention | **未涵蓋 24 層 linear attention**。TA 涵蓋 `in_proj_qkv`、`in_proj_z`、`out_proj` [程式]。若失敗是「讀 context 讀錯」，涵蓋 attention 類模組可能重要 [推論]；需要對照 |
| epochs | 1 | 小資料（1–2k）可能需要 2–3 epoch；以 val 上的 oracle 一致率決定 |
| batch | 32k token | 單步樣本約 15k → 一個 batch 約 2 筆；梯度雜訊大，可用梯度累積 |
| dropout | 0.05 | 小資料時可保留 |
| max_len | 16,384 | 若平均 15.5k，部分樣本可能超過 → 需檢查截斷比例 |

**一個重要但容易忽略的點**：推論時 temperature = 0.7。訓練後模型若只把正確動作的機率從 40% 提到 60%，抽樣時仍有 40% 做錯。R044 的「同 persona 3 次取樣一致率 0.53–0.58」[資料] 顯示 base 的輸出分布很「平」。**LoRA 的目標之一是讓正確動作的機率夠集中**，所以評估時要用 temperature 0.7 取樣多次，不能用 greedy。

### 3.14 訓練框架、硬體需求與運算成本

| 項目 | 現況／選項 |
|---|---|
| 框架 | 自有 `training/sft/`（已驗證可訓練、可載入 vLLM）[程式]；DPO／GRPO 需要 TRL（`trl-training` skill 可用）或自寫 |
| 硬體 | 實驗室 RTX 3090（24 GB）；Colab（AGENTS.md #12，需 notebook 形式） |
| kernel | Qwen3.5 linear attention 需要 fla + causal-conv1d，否則走很慢的 fallback；R012 已確認可 import [資料] |
| 記憶體 | bf16 + gradient checkpointing，max_len 16k：峰值 16 GB [資料] |

**成本總表 [估]**（3090；以 R012、R044 實測外推）

| 工作 | 單位成本 | 典型規模 | 估計 |
|---|---|---|---|
| 單步 SFT | ~10 s/筆 | 1,000–2,000 筆 × 1–2 epoch | 2.7–11 h |
| 單步 DPO | ~25 s/對 | 1,000 對 | ~7 h |
| 單步生成（RFT 候選、負樣本、離線評估） | ~1 h / 1,000–1,500 次 | 1,000 狀態 × 4 | ~3 h |
| 離線評估（R044 式，100 回合 × 3 取樣） | — | 1 個 adapter | ~0.3–0.5 h |
| 市場驗證 | 45–52 min/市場 | 2–4 個市場 | 1.5–3.5 h |
| 單步 GRPO | ~80 s/prompt + 生成 | 500 prompt | > 11 h |
| 市場層級 RL | — | — | 不可行 |

---

## 4. 方法比較總表

| 方法 | 對準的失敗 | 資料來源 | 證據等級（對本專案） | 3090 成本 | 難度 | 需先解釋（AGENTS #3） |
|---|---|---|---|---|---|---|
| SFT（官方資料） | 格式（非瓶頸） | 官方 2,299 條 | 類比；有學到重複購買的風險 | 中–高 | 低 | 否 |
| **SFT（oracle 蒸餾 + 干擾歷史）** | **state grounding** | oracle + 已有／新歷史 | **類比 + 本專案 R044b 的直接動機** | 中 | 中 | 否（但需理解 exposure bias） |
| RFT（單步，oracle 驗證） | 同上 | 模型自己 + oracle 篩選 | 類比 | 中 | 中 | 否 |
| DAgger 迭代 | exposure bias | 學生自己的市場軌跡 + oracle | 理論（模仿學習） | 中–高 | 中–高 | 是 |
| DPO（step-level） | 特定錯誤動作（重複購買） | oracle vs 模型錯誤輸出 | 類比（ETO） | 中–高 | 中 | **是** |
| 單步 GRPO | 選擇最佳化 | oracle 獎勵 | 類比；P8 偏負 | 高 | 高 | **是** |
| 市場 RL | 長期策略 | 市場 rollout | 偏負 | 不可行 | 很高 | **是** |
| 推理蒸餾（短模板推理） | 多候選計算 | oracle 模板 | 推論 | 中 | 中 | 是 |

---

## 5. 候選 LoRA 開發方向

**共同前提**：
- 都只針對 buyer（seller 沒有失敗證據）。
- 都以「oracle 能算出正確答案」的單步購買決策為核心。
- 都不改 persona、規則、歷史管理。

### L1　Grounding SFT：干擾歷史下的 oracle 動作蒸餾

- **假說**：在含有真實歷史（含錯誤動作、成交通知、舊 board）的 context 上，以 oracle 動作做 SFT，能降低 D（買不在 `utility_of_next_unit` 的商品），且不增加 W（錯誤等待）。
- **為什麼排第一**：直接對準 R044b 的主要發現；資料可由 CPU 產生；pipeline 已存在。
- **資料**：R011（及 R042-E 若有）的 buyer observation，重建 6 回合 context；oracle 標籤；必要時加反事實歷史增強。
- **Pilot 規模 [估]**：~1,000 筆、1 epoch，~3 GPU-h；R044 式離線評估（新 economy 的狀態）~0.5 h。
- **主要風險**：歷史來源不是自己的（exposure bias）；oracle 近視。
- **對 persona 的影響**：LoRA 若把「只依當前狀態」烤進權重，3 個 persona 都受益；但也可能降低 persona 的可調性。

### L2　Persona-conditioned Grounding SFT

- **假說**：把 persona 文字放進訓練 context、目標動作依該 persona 的規則決定，LoRA 學到的是「**在干擾下執行 persona 的規則**」，而不是單一策略。
- **差異**：L1 學一個固定策略；L2 學「遵循指令的能力」。R044b 的 A4 交互作用（persona 在乾淨 context 有效）是 L2 的直接動機。
- **好處**：保留 3 個 persona 的投資組合價值（D2 決策）。
- **前提**：persona 本身要有用。**這正是 R042-E 要回答的問題。**
- **成本**：同 L1，但需要多個 persona 的標籤規則 → 資料量 × persona 數。

### L3　L1/L2 + 一輪 DAgger

- **假說**：第一版 LoRA 在市場中產生自己的歷史 → oracle 重標 → 再訓練，可修正 exposure bias。
- **前提**：L1 或 L2 的第一版在離線評估有進步。
- **成本**：+1–2 個市場（~1.5 h）+ 再訓練（~3 h）。9 天內最多一輪。

### L4　Step-level DPO 修正重複購買

- **假說**：在 SFT 後，以「同一 observation 下 oracle 動作 vs 模型自己的重複購買」做 DPO，能進一步壓低 D。
- **前提**：SFT 後 D 仍明顯高於 0；有足夠的模型自己產生的負樣本（R044 已有 ~25%）。
- **風險**：新技術，需先確認理解（AGENTS.md #3）；β 等超參數需要調。
- **定位**：第二步，不是第一步。

### L5　短模板推理 + 動作（Reasoning-distilled SFT）

- **假說**：讓 LoRA 在 tool call 前輸出極短、可驗證的候選計算，能改善「選品」（R_excl_dup），同時因為推理內容是正確的當前狀態，歷史反而變乾淨。
- **前提**：R042-E 顯示選品錯誤（不只是重複購買）佔損失的顯著部分；token 預算夠。
- **風險**：可見推理會進入歷史；寫法不自然會增加遺忘（§3.7 的低困惑度論點）。

### L6　Context Preference Learning（2026-12-12 依交接新增）

- **來源**：Wan et al. 2026（只讀摘要 [文獻]）。多輪 agent 會把自己先前的回覆當成 few-shot 範例來模仿（conversational inertia），context 越長越強。他們的做法：**同一個狀態下**，短 context 產生的動作比長 context 的慣性低，以此建立偏好對（不需要環境獎勵），再用 DPO 讓模型偏好低慣性的回答。
- **與本專案的對應**：R044b 的 C2（無歷史）降低 D，正是「短 context 的回答較好」；交接中的「抄舊效用值」正是「模仿自己的舊回覆」。
- **好處**：不依賴 oracle，所以**避開了缺貨 regret = 0 的盲點**；偏好對可以用離線生成取得。
- **風險**：C2 下 B0 大量等待（W 0.52）→ 短 context 的回答不一定較好，配對時需要篩選（例如以 oracle 排除「該買卻等」的短 context 回答，但這又引回 oracle）。屬於 DPO，需先確認理解（AGENTS.md #3）。
- **證據**：類比；交接文件指出 R046b 的 S1（清空自己的推理）與 P-terse 結果可說明它在本專案的相關性。第二批結果（§1.5）：S1 降 D 但也降 V → 支持「短 context 的回答慣性較低」，同時提醒 chosen 必須先排除 V 錯誤。

**現階段不建議**：官方資料直接 SFT（對 buyer 可能有害、成本高）；seller LoRA（無失敗證據）；GRPO 與市場 RL（成本、時間、證據都不支持）；強 API 蒸餾（需另外同意，且 oracle 已能涵蓋核心決策）。

### 5.6 需要等待的 R042-E 結果

> **2026-12-12 更新**：persona 方向不再上市場（§1.5），這張表不會由 R042-E 回答。Q1 已由 R046 給出方向（指示壓不過歷史中的示範）；Q2–Q7 改由 LoRA 自己的 pilot 回答。下表保留作為 LoRA pilot 要量測的問題清單。

以下問題的答案會改變方向選擇。我不知道 R042-E 的完整設計；若 R042-E 沒有記錄某一項，就表示那個問題要另外回答。

| # | 問題 | 若答案是… | 對 LoRA 方向的影響 |
|---|---|---|---|
| Q1 | persona（P-AB／P-AB′）在**自己的歷史**下，市場中的 M_dup／D 是否下降？ | 明顯下降 | buyer 的主要問題 persona 就能解；LoRA 降為次要，或轉向 L5（選品） |
| | | 沒有下降 | **L1 或 L2 的價值上升**；且證明干擾不只來自「別人的歷史」 |
| Q2 | oracle 單步 regret 與市場實際 surplus 是否一致？（例如 agent 層級的 R 與 surplus 的關係） | 一致 | oracle 可當老師與開發指標 |
| | | 不一致 | **所有 oracle 方向都要暫停**，先修正 oracle（例如加入搶購、預算、時機） |
| Q3 | 市場中的損失分解：重複購買／選品錯誤／搶購失敗／錯誤等待／無效呼叫各佔多少？ | 搶購失敗為主 | LoRA 能修的部分很小 |
| | | 重複購買為主 | L1／L2／L4 |
| | | 選品為主 | L5 |
| Q4 | 自己的歷史下，D 是否隨歷史長度上升（≤ 2 回合 vs ≥ 3 回合）？ | 是 | 干擾歷史是必要的訓練資料成分（L1 的增強設計） |
| Q5 | persona 在市場中的 W（不買）與 V（有效率）？ | W 很高 | 訓練資料要強調「該買時要買」 |
| Q6 | B1 的市場變異（σ_B1）與每市場時間 | 變異仍大 | LoRA 的驗證只能以機制指標為主（§3.12） |
| Q7 | `private_state` 的使用率與內容 | 被大量使用且有錯 | `private_state` 寫法成為額外的訓練目標 |

**決策樹（概念示意，不是計畫）**

```mermaid
graph TD
  A[R042-E 結果] --> B{Q2：oracle regret<br/>與 surplus 一致？}
  B -- 否 --> X[先修 oracle，暫停 L1–L5]
  B -- 是 --> C{Q1：persona 在自己的歷史下<br/>降低 M_dup？}
  C -- 是 --> D{Q3：剩下的損失以什麼為主？}
  D -- 選品 --> L5[L5 短推理]
  D -- 搶購／運氣 --> N[LoRA 價值低，<br/>資源轉向 seller 或評估]
  C -- 否 --> E{persona 在乾淨 context 有效<br/>R044b A4 已顯示是}
  E --> L2[L2 persona-conditioned SFT]
  E --> L1[L1 grounding SFT<br/>若想要固定策略]
  L1 --> L3[L3 一輪 DAgger]
  L2 --> L3
  L3 -. 若 D 仍高 .-> L4[L4 step DPO]
```

### 5.7 時程現實（code 截止 2026-12-20）

- 可用時間約 9 天，扣掉打包、`training/README.md`、`download.sh`、重現性檢查（重現失敗 = 0 分），**真正的訓練與驗證窗口大約 5–6 天**。
- 一個方向的最小閉環 [估]：資料建構（CPU，1 天）→ SFT pilot（~3 GPU-h）→ 離線評估（~0.5 h）→ 2 個市場（~1.7 h）→ 決定是否提交。**大約 1 個方向 + 0–1 輪 DAgger。**
- 因此在 R042-E 結果出來之前，最有價值的準備工作是「**不需要 GPU、而且任何方向都用得到的**」：oracle 標籤器、資料品質檢查、target modules 的 Gate 2 載入確認。這些是否要做、何時做，由你決定。

---

## 6. 已驗證 / 可能 / 未回答

**已驗證**
- 失敗不在格式；buyer 的主要失敗是重複購買（state grounding）。
- 拿掉歷史可大幅降低 D；persona 只在沒有歷史時拉開 regret 差距（R044b A4）。
- TA adapter 掛了 linear attention 層，且在同一個 vLLM 上服務 → linear attention 的 LoRA 在評分環境中很可能可用。
- SFT pipeline 可以訓練、可以載入 vLLM、輸出可解析（R012）。
- 本文件引用的 32 篇論文 ID、標題、第一作者均以 arXiv API 核對。

**可能的解釋（未驗證）**
- LoRA 能學會「忽略過期歷史」，就像 RAG 模型能學會忽略無關段落。
- 單步 oracle 是夠好的老師。
- linear attention 層的 LoRA 對 context 讀取類錯誤更有效。
- 短、正確的輸出會讓之後的歷史更乾淨，形成正向循環。

**尚未回答**
- 自己的歷史下的干擾程度（R042-E）。
- oracle regret 與市場 surplus 的關係（R042-E 或另外分析）。
- LoRA 改善能否在 9 天內以足夠的統計檢定力被確認。
- seller 是否需要任何訓練。

---

## 7. Active Recall：核心知識

建議用法：先不看本文件作答，再對照；答不出來的標記，下次優先複習。分三層，第一層是做決策前**必須**能答的。

### 第一層：做方向選擇前必須能答

1. LoRA 的 W = W₀ + (α/r)·BA 中，為什麼 B 初始化為 0？如果把 r 從 16 改成 32、α 不變，等效的更新幅度會怎樣？
2. 用一句話說明 SFT、DPO、GRPO 各自需要什麼資料、學習訊號從哪裡來。
3. 為什麼「市場層級的 profit」不適合當 DPO 配對或 GRPO 獎勵，而「單步 oracle regret」相對適合？單步 oracle 又有什麼盲點？
4. R044b 中，哪一個比較是「LoRA 可能有獨特價值」的證據？它的 CI 是多少？它**不能**證明什麼？
5. 什麼是 exposure bias？為什麼「在 R011 別人的歷史上訓練」可能不夠？DAgger 怎麼處理它？
6. 為什麼 C2（沒有歷史）時 B0 的 W 會升到 0.52？這對訓練資料的設計有什麼警告？
7. 「用 oracle 產生標籤、再用 oracle regret 評估」為什麼一定會看起來變好？要怎樣才能證明市場真的變好？

### 第二層：設計資料與訓練時需要

8. 滑動 6 回合視窗為什麼讓相鄰回合的 context 不能共用計算？這對 SFT 成本的影響是什麼？
9. 訓練目標裡加入推理文字，會怎樣影響「之後回合的歷史」？R044 有什麼相關觀察？
10. 為什麼 train/val 要以市場為單位切，不能以回合為單位？
11. 一個 LoRA 要服務 3 個 persona：L1（固定策略）與 L2（persona-conditioned）各自的好處與風險？
12. Qwen3.5-4B 有哪兩種層？R012 的 adapter 漏掉哪些模組？TA 的 adapter 怎麼設？
13. Lee et al. 2026 對「LoRA 變體 vs 學習率」的主要結論是什麼？它對我們的超參數優先順序有什麼含意？
14. 為什麼推論 temperature 0.7 會讓「正確動作的機率從 40% 升到 60%」的改善在市場中看起來很小？
15. RFT／ReST-EM 與「整場市場 profit 篩選」差在哪裡？為什麼前者在本專案可行？

### 第三層：延伸理解

16. DPO 損失中的 β 控制什麼？β 太小會發生什麼？
17. GRPO 為什麼不需要 critic？群組內獎勵全部相同時會發生什麼？
18. Biderman et al. 2024 說 LoRA「學得少、忘得少」，這對我們是好消息還是壞消息？為什麼？
19. Wu et al. 2025 的低困惑度 token 論點，對「目標輸出要用什麼寫法」有什麼啟發？
20. Yoran et al. 2023 用多少資料就讓模型對無關 context 穩健？這個證據遷移到 agent 歷史時，有哪些不同？
21. 為什麼 QLoRA 在 3090 上目前不需要？在什麼情況下才會需要？
22. 如果 R042-E 顯示 persona 在自己的歷史下就有效，LoRA 研究應該轉向哪裡？

---

## 8. 本文件沒有做的事

- 沒有修改 persona、市場規則、歷史管理、R042-E 的任何設定或程式。
- 沒有啟動訓練、生成資料或任何 GPU 運算。
- 沒有寫 Spec 或 Ticket；§5 的方向是候選，不是計畫。
- 沒有讀論文全文；所有 [文獻] 主張是摘要層級。
- 沒有更新 Research Wiki（本次不是實驗；若要把新論文 ingest，需另外決定）。

---

## 9. 參考文獻（arXiv API 已核對 ID、標題、第一作者，2026-12-11）

**LoRA 與超參數**
- Hu et al. 2021. LoRA: Low-Rank Adaptation of Large Language Models. [2106.09685](https://arxiv.org/abs/2106.09685)
- Dettmers et al. 2023. QLoRA: Efficient Finetuning of Quantized LLMs. [2305.14314](https://arxiv.org/abs/2305.14314)
- Kalajdzievski 2023. A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA (rsLoRA). [2312.03732](https://arxiv.org/abs/2312.03732)
- Hayou et al. 2024. LoRA+: Efficient Low Rank Adaptation of Large Models. [2402.12354](https://arxiv.org/abs/2402.12354)
- Biderman et al. 2024. LoRA Learns Less and Forgets Less. [2405.09673](https://arxiv.org/abs/2405.09673)
- Lee et al. 2026. Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning. [2602.04998](https://arxiv.org/abs/2602.04998)（課程投影片 p.65 引用）
- Wu et al. 2025. Mitigating Forgetting in LLM Fine-Tuning via Low-Perplexity Token Learning. [2501.14315](https://arxiv.org/abs/2501.14315)（課程投影片 p.65 引用）

**SFT／Agent tuning／Tool calling**
- Chen et al. 2023. FireAct: Toward Language Agent Fine-tuning. [2310.05915](https://arxiv.org/abs/2310.05915)
- Zeng et al. 2023. AgentTuning: Enabling Generalized Agent Abilities for LLMs. [2310.12823](https://arxiv.org/abs/2310.12823)
- Chen et al. 2024. Agent-FLAN. [2403.12881](https://arxiv.org/abs/2403.12881)
- Laskar et al. 2026. SFT or RL for Tool-Calling Agents? [2609.17848](https://arxiv.org/abs/2609.17848)
- Yao et al. 2022. ReAct: Synergizing Reasoning and Acting in Language Models. [2210.03629](https://arxiv.org/abs/2210.03629)
- Yao et al. 2024. τ-bench. [2406.12045](https://arxiv.org/abs/2406.12045)

**偏好學習與 RL**
- Rafailov et al. 2023. Direct Preference Optimization. [2305.18290](https://arxiv.org/abs/2305.18290)
- Ethayarajh et al. 2024. KTO: Model Alignment as Prospect Theoretic Optimization. [2402.01306](https://arxiv.org/abs/2402.01306)
- Song et al. 2024. Trial and Error: Exploration-Based Trajectory Optimization for LLM Agents (ETO). [2403.02502](https://arxiv.org/abs/2403.02502)
- Shao et al. 2024. DeepSeekMath（GRPO）. [2402.03300](https://arxiv.org/abs/2402.03300)
- DeepSeek-AI 2025. DeepSeek-R1. [2501.12948](https://arxiv.org/abs/2501.12948)
- Qian et al. 2025. ToolRL: Reward is All Tool Learning Needs. [2504.13958](https://arxiv.org/abs/2504.13958)
- Zhou et al. 2024. ArCHer: Hierarchical Multi-Turn RL. [2402.19446](https://arxiv.org/abs/2402.19446)
- Wang et al. 2025. RAGEN: Self-Evolution in LLM Agents via Multi-Turn RL. [2504.20073](https://arxiv.org/abs/2504.20073)

**自產資料、蒸餾、模仿學習**
- Zelikman et al. 2022. STaR: Bootstrapping Reasoning With Reasoning. [2203.14465](https://arxiv.org/abs/2203.14465)
- Yuan et al. 2023. Scaling Relationship on Learning Mathematical Reasoning with LLMs（RFT）. [2308.01825](https://arxiv.org/abs/2308.01825)
- Singh et al. 2023. Beyond Human Data（ReST-EM）. [2312.06585](https://arxiv.org/abs/2312.06585)
- Ross et al. 2011. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning（DAgger）. [1011.0686](https://arxiv.org/abs/1011.0686)

**Context 干擾與穩健性**
- Shi et al. 2023. Large Language Models Can Be Easily Distracted by Irrelevant Context. [2302.00093](https://arxiv.org/abs/2302.00093)
- Yoran et al. 2023. Making Retrieval-Augmented Language Models Robust to Irrelevant Context. [2310.01558](https://arxiv.org/abs/2310.01558)
- Liu et al. 2023. Lost in the Middle: How Language Models Use Long Contexts. [2307.03172](https://arxiv.org/abs/2307.03172)
- Wan et al. 2026. Mitigating Conversational Inertia in Multi-Turn Agents. [2602.03664](https://arxiv.org/abs/2602.03664)（2026-12-12 由交接文件提出，arXiv API 已核對）

**談判與市場（沿用第一輪，見 RESEARCH_MAP）**
- Xia et al. 2024. Measuring Bargaining Abilities of LLMs（OG-Narrator）. [2402.15813](https://arxiv.org/abs/2402.15813)
- Bansal et al. 2025. Magentic Marketplace. [2510.25779](https://arxiv.org/abs/2510.25779)
- Oh et al. 2026. MERIT Feedback Elicits Better Bargaining in LLM Negotiators（AgoraBench）. [2602.10467](https://arxiv.org/abs/2602.10467)
