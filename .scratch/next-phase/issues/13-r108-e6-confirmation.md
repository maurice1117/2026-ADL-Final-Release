# 13: R108（seller 組合在 E6 的確認）：工程準備

**Status:** resolved（2026-12-27：工程由 r108-eng session 完成並驗收；完整 pytest 926 passed、19 skipped）
**Blocked by:** None
**依據：** `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_04.md` §3.13（使用者 2026-12-27 核准，`NP2-CONFIRM` 上限 5.0）

## What to build

R108 是 R106 換經濟體、換一個席位。盡量沿用 R106 的程式，不要另寫一套。

- `experiments/R108_seller_persona.yaml`：`run_id: R108`、`milestone: NP2-CONFIRM`、`compute_budget_gpu_h: 5.0`、item 檔 `scenarios/generated/items_E6.json`（sha256 取自 `experiments/R101_seller_persona.yaml`，並用程式核對檔案實際的 hash）、Phase 1、`rotate: true`、`ta_anchors: false`、`seed: 0`。其餘（LoRA、thinking 關、`buyer_mix` 的 5 TA ＋ 3 R093 ＋ 2 base）與 `experiments/R106_seller_persona.yaml` 相同。seller 五席：

  | 席位 | seat_name | persona | round 1–3／4／5 的倍數 |
  |---|---|---|---|
  | S-B0 | SB0 | `agents/example_student/seller/persona_1.md` | — |
  | S-D3 | SPD3 | `personas/np_sp_d3.md` | 1.3／0.95／0.85 |
  | S-F3 | SPF3 | `personas/np_sp_f3.md` | 1.2／0.95／0.85 |
  | S-E3 | SPE3 | `personas/np_sp_e3.md` | 1.15／0.95／0.85 |
  | S-G3 | SPG3 | `personas/np_sp_g3.md` | 1.05／0.95／0.85 |

  五個 persona 都已凍結登記，不新增、不重新登記。
- `adlresearch.sellermarket` 加 `--study R108`：
  - gate（rotation 0）：受測者 S-D3、S-F3、S-E3、S-G3，比較對象 S-B0，門檻不變（no_call ≤ 20%；X1、X2 的受測 − S-B0 ≤ +2 個百分點）；至少一個通過才 GO。
  - 工程檢查、F1–F5、無效回合比例、「賣給三種 buyer」沿用 R106。沒有 S-L3，所以不出低品級那一節。
  - 新增（只描述）「三種 buyer 的每席 surplus」：公開 TA、R093、base 各自的每席平均 surplus（5 次 rotation 合計，另列每次 rotation）。
  - 5 次 rotation 的報告多一節「用途判讀（計畫 04 §3.13）」，只列數字與是否符合：
    1. S-D3、S-F3、S-E3 中平均利潤最高的一席減 S-B0 是否 ≥ $25，以及這三席是否都在 gate 門檻內（no_call ≤ 20%、X1 與 X2 減 S-B0 ≤ +2 點，5 次合計）。
    2. 同一個 rotation 內 S-G3 利潤高於 S-F3 的次數（／5），是否 ≥ 4。
- `docs/research/LAB_3090_RUNBOOK.md` 加一節 R108，比照 §14（R106）：里程碑 `NP2-CONFIRM: 5.0` 由使用者在實驗室機加上；R093 的 adapter 已在實驗室機的 `runs/sft/R093_buyer_full/adapter`（指令仍保留 `cp -rn`）；rotation 0 與其餘 rotation 都放在 tmux 裡；打包並複製到 Windows 桌面。加在檔案最後、用下一個編號，不改既有章節。

## Acceptance criteria

- [x] assert：R108 的 seller 是上表五席、buyer 是 5 TA ＋ 3 R093 ＋ 2 base、item 檔是 E6 而且 hash 與檔案相符、宣告值 5.0。
- [x] 既有 run 的 config hash 與分析結果不變；在本機已有的 `runs/R106`、`runs/R104` 上重跑 `analyze` 的結果不變（比對時忽略換行符號）。
- [x] 新指標（三種 buyer 的每席 surplus、兩條用途判讀）在構造資料上的測試；預期值用程式算，推導寫在註解（AGENTS #16）。邊界要測：差剛好 $25、S-G3 高於 S-F3 剛好 4 次與 3 次。
- [x] `--mock-llm` 端到端（rotation 0 → gate → resume → analyze）。
- [x] `python -m adlresearch.sellermarket check --study R108` 通過。
- [x] 完整 pytest 通過（輸出寫到檔案、看 exit code；約 12 分鐘，目前是 905 passed、19 skipped）。

## Constraints

- 不改 `adlmarket/`、`agents/`、`experiments/lab_caps.yaml`、`personas/`、`experiments/frozen_registry.json`。
- 不 commit、不 push；不跑需要 GPU 的東西；不開 sub-agent。
- `runs/R045b` 與 `runs/R045_analysis/` 不能讀。E2、E3、E4、E5、H1–H3 的 item 檔不用。
- 不動 `refine-logs/`、`research-wiki/`、`tmp/`；不動另一個 session 的檔案（`adlresearch/dminject.py`、`adlresearch/preflight.py`、`adlresearch/lab_lint.py` 與它們的測試、`.scratch/next-phase/issues/11-*`、runbook §13）。
- `personas/_pytest_standin_*.md` 是測試殘留，不要刪也不要用。
