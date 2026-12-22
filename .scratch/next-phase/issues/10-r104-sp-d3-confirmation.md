# 10: R104 SP-D3 寫法與三個倍數的確認：工程準備

**Status:** resolved（2026-12-22：工程由 r104-eng session 完成並驗收，完整 pytest 832 passed、17 skipped；三個 persona 經使用者同意後登記）
**Blocked by:** None
**依據：** `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_03.md` §5–§7（使用者 2026-12-22 核准照草稿進行）

## What to build

- `adlresearch.sellerpersona`：新增 SP-D3 系列三個 persona（S-C3、S-D3、S-E3）。
  - 文字照計畫 03 §7.1 的英文草稿，一個字都不改，只把規則 1 的三個倍數換成參數：round 1–3 的倍數（1.5／1.3／1.15）、round 4 的倍數、round 5 的倍數。
  - round 4、5 的倍數目前三個都是 0.95、0.85（計畫 §7.2）；主 session 的 CPU 模擬結果出來後可能會改 S-C3、S-E3 的這兩個數字，所以寫成每個 persona 各自的常數，集中在一處。
  - 檔名 `personas/np_sp_c3.md`、`np_sp_d3.md`、`np_sp_e3.md`；registry 名稱 `np_sp_c3`、`np_sp_d3`、`np_sp_e3`。
  - 指令 `generate-d3`（寫三個檔）與 `register-d3`（add-only 登記三個；**這張 ticket 不執行 `register-d3`**，要等使用者看過定稿文字）。
  - 既有凍結檔案的內容與 registry hash 不變。
- `experiments/R104_seller_persona.yaml`：`run_id: R104`、`milestone: NP-SELLER4`、`compute_budget_gpu_h: 5.0`、E7（`scenarios/generated/items_E7.json`，sha256 與 R103 的設定檔相同）、Phase 1、`rotate: true`、`ta_anchors: false`、`seed: 0`。5 個席位，全部 thinking 關（不寫 `reasoning`）、identity LoRA（與 R103 相同的 `lora_ref`）：

  | 席位 | seat_name | persona |
  |---|---|---|
  | S-B0 | SB0 | `agents/example_student/seller/persona_1.md` |
  | S-D2 | SPD2 | `personas/np_sp_d2.md` |
  | S-D3 | SPD3 | `personas/np_sp_d3.md` |
  | S-C3 | SPC3 | `personas/np_sp_c3.md` |
  | S-E3 | SPE3 | `personas/np_sp_e3.md` |

- `adlresearch.sellermarket` 加 `--study R104`：
  - gate（rotation 0）的受測者是 S-D3、S-C3、S-E3，比較對象 S-B0，門檻不變（no_call ≤ 20%；X1、X2 的受測 − S-B0 ≤ +2 個百分點）；至少一個通過才 GO。
  - `fidelity=True`、`thinking_on=()`：五個席位都不能有推理文字（沿用 `sellerfidelity.thinking_problems`）。
  - SP-D3 系列的規則價：round 1–3 = 該 persona 的倍數 × list，round 4、5 = 該 persona 的 round 4、5 倍數 × list，下限 1.1 × cost。目標價符合率、F3、F5 用這個規則價（比照 SP-D2 現有的做法）。
  - 新增彙總指標「無效回合比例」=（F1 ＋ F2 ＋ F3 的呼叫數）÷ 回合數，逐席位市場與逐席位合計都列出；F3 是 None 的席位（S-B0）只加 F1 ＋ F2。
  - 5 次 rotation 的報告多一節「用途判讀（計畫 03 §7.3）」，只列數字與是否符合，不寫結論：
    - S-D3 對 S-D2：無效回合比例與 F4（未上架單位）是否都不高於 S-D2。
    - S-C3、S-E3：5 次 rotation 合計的 no_call、X1 − S-B0、X2 − S-B0 是否在 gate 門檻內。
- `docs/research/LAB_3090_RUNBOOK.md` 加一節 R104（比照 §11 R103 的結構：更新程式碼、加里程碑 `NP-SELLER4: 5.0`、check 與 preflight、rotation 0 與 gate、resume、打包並複製到 Windows 桌面；單一市場的停止上限 75 分鐘）。commit sha 留 `<完整 sha>`，主 session 會填。

## Acceptance criteria

- [ ] assert：三個 persona 都 ≤ 8,000 字元；S-D3 的文字與計畫 03 §7.1 的區塊逐字相同；三個檔只差規則 1 的倍數。
- [ ] 既有 registry entry 的 hash 不變；`register-d3` 未登記時，`sellermarket check --study R104` 用清楚的訊息停下（比照 R103 的 `register-d2`）。
- [ ] 無效回合比例、SP-D3 規則價在構造資料上的測試；預期值用程式算，推導寫在註解（AGENTS #16）。
- [ ] 在本機已有的 `runs/R103` 上，`--study R103` 的分析結果不變（新增欄位除外）。
- [ ] `sellermarket check --study R104`（測試裡用暫時的 registry）：5 個市場、每場 5 個 seller ＋ 10 個公開 TA buyer、沒有 TA seller、每個席位 5 組不同庫存。
- [ ] `--mock-llm` 端到端：rotation 0 → gate → resume → analyze。
- [ ] 完整 pytest 通過（輸出寫到檔案、看 exit code，不要用管線遮住失敗）。

## Constraints

- 不改 `adlmarket/`、`agents/`、`experiments/lab_caps.yaml`、既有的 `personas/*.md` 與 `experiments/frozen_registry.json` 的既有 entry。
- 不執行 `register-d3`；不 commit、不 push。
- `runs/R045b` 與 `runs/R045_analysis/` 不能讀。E4、E5、E6 的 item 檔不用。
- 不跑任何需要 GPU 的東西。
- `tmp/next_phase/`、`refine-logs/`、`research-wiki/` 由主 session 編輯，這張 ticket 不要動。
