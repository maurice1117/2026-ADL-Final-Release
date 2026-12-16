# 05: R084 離線評估（GPU，⛔ 待授權）

**Status:** done（G-E GO，2026-12-16）
**Blocked by:** 04
**依據：** 計畫 §7.1、§7.2、§7.4

## What to build
- 主評估 720、persona 相容 320、shortcut 探針 ≤ 240；總數上限 1,280（程式拒絕超過）。
- 種子 `_gen_seed(0, persona_cond, tid, k)`，adapter 不進種子。
- context-level 與 agent-market cluster bootstrap 兩種 CI。
- G-E 由程式輸出 GO／NO-GO／REVIEW（V −3 pp、W +3 pp）／INVALID。

## 2026-12-16 實作（CPU；GPU 執行尚未批准）
- `adlresearch/l1eval.py`（prepare／precheck／run／summarize）與 `tests/test_l1eval.py`（12 個測試）；runbook §7f 是草稿。
- 本機用真實資料驗證（CPU）：
  - `prepare`：
    - main 120（bulk 31、stale 11、wait 4、clean 8、trap 61、other 5）；
    - compat 40；
    - probe 27（符合條件的 context 全部只有 27 個，≥ 10，所以會報告比例）；
    - 共 1,160 次生成（main 720、compat 320、probe 162，與 main 重疊的 7 個 context 不重複生成），上限 1,280；
    - 預估 1.06 GPU-h（不含啟動）；selection `sha256:c47a6888…`。
  - `precheck`：173/173 個重建的 prompt 等於 R081 val prompt；3 種 persona 的部署 request 都只有 system message 不同。
  - `summarize`：用合成生成跑過整條流程（L1 填訓練標籤 → D、R ≈ 0），可以正常產出 summary.md。
- 計畫沒寫、由程式決定的地方（已寫在模組 docstring，請使用者確認）：
  1. 分層採用比例配置（最大餘數法）；
  2. compat 從 main 沒選到的 context 中抽；
  3. probe 可以與 main／compat 重疊，重疊的生成共用；
  4. probe 只看歷史中的 `buy_listed`；
  5. 「adapter 未生效」定義為 B0／L1 的配對生成全部相同；
  6. B0 用 identity LoRA（計畫 §2），不用 base model；R044／R046 的 B0 是直接用 base model。
- 2026-12-16：使用者同意上述 6 點，並**批准 R084**（宣告 2.0 GPU-h；L1 已用 5.010 / 12.0）。
- 2026-12-16 R084 第一次啟動在比對 adapter 時被拒絕：`hash_file` 回傳的值帶 `sha256:` 前綴，登記值是純 hex，所以實際上是同一個檔案。程式在寫 manifest 之前就停了，沒有記任何 GPU-h。已修正（`check_l1_adapter`），並附回歸測試（修正前會失敗）。
- 2026-12-16 R084 完成（`53fc7f7`，1.266 GPU-h，1,160 次生成，infra 0）：**G-E GO**。主評估 L1 − B0：D −0.278 [−0.355, −0.208]、V +0.122、W −0.052、R −12.77、R_excl_dup −6.92；cluster bootstrap 只有 W 上界碰到 0。L1 主評估 V 1.000、D 0.000、全部 qty 1。probe 買 X：0.309 → 0.926。本機重算 summarize 與實驗室一致。細節見計畫 §14.4、`runs/R084/summary.md`。下一步 R085 需要使用者決定與批准。
