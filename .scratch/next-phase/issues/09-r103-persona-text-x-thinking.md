# 09: R103 seller persona 文字 × thinking 的 2 × 2 pilot：工程準備

**Status:** resolved
**Blocked by:** None
**依據：** `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_03.md` §1–§3（草稿，2026-12-22）

## What to build
- CPU 模擬比較 M-keep 與 M-round（計畫 §1.1），照事前登記的選法決定降價規則。
- `adlresearch.sellerpersona`：新增 SP-D2（計畫 §1.2 定稿後的文字）；只新增 registry entry，既有凍結檔案的內容與 hash 不變。
- `adlresearch.materialize`／`adlresearch.config`：每個 variant 可選的 `reasoning`（預設 false，既有 run 的輸出不變）。
- 把 `tmp/next_phase/r101_fidelity.py` 的逐回合分類移進版控，照計畫 §2.3 的 F1–F5、T1–T2 定義實作並寫測試；在 R101 資料上重現計畫 02 §8.1 的數字。
- `experiments/R103_seller_persona.yaml`（E7、5 個席位、`ta_anchors: false`、`rotate: true`、seed 0、`compute_budget_gpu_h: 7.0`、`milestone: NP-SELLER3`）。
- `adlresearch.sellermarket` 加 `--study R103`（gate 的受測者是 S-D2、S-D-T、S-D2-T；門檻不變）。
- `docs/research/LAB_3090_RUNBOOK.md` 加一節 R103。

## Acceptance criteria
- [ ] assert：SP-D2 ≤ 8,000 字元；既有 registry hash 不變。
- [ ] `reasoning` 預設時，R096／R101 的 materialize 輸出與既有測試不變；設為 true 的席位 `agent.yaml` 寫 `reasoning: true`。
- [ ] F1–F5、T1–T2 在構造資料上的測試；R101 上 S-E rotation 3 的 F1 = 23（22 次不存在的編號 ＋ 1 次庫存為 0；原先寫 22 是主 session 漏算後者，2026-12-22 更正）、F4 = 34。
- [ ] `sellermarket check --study R103`：5 個市場、每場 5 個 seller ＋ 10 個公開 TA buyer、沒有 TA seller。
- [ ] `--mock-llm` 端到端：rotation 0 → gate → resume → analyze。
- [ ] 完整 pytest 通過。
