# 06: R098–R100 蒸餾訓練、離線 gate、市場（條件式）

**Status:** needs-triage
**Blocked by:** 05；使用者把 `NP-DISTILL` 寫入 `lab_caps.yaml`；使用者決定 SFT 在實驗室或 Colab 跑
**依據：** 計畫 §3.3、§3.4

## What to build
- R098 SFT：設定沿用 R093（rank ≤ 32）。若在 Colab 跑，寫成 notebook（AGENTS.md 第 12 條）。
- R099 離線 gate：重用 `adlresearch.seller_replay` 的流程與 Seller V1 §5–§6 的指標和判定，在保留的 R096 context 上比較蒸餾 LoRA 與 identity。
- R100 市場：R096 的配置，受測席位換成蒸餾 LoRA；用 ticket 03 的分析模組。
- runbook 與打包回傳同 ticket 04 的要求。

## Acceptance criteria
- [ ] dry-run assert：LoRA rank ≤ 32、target modules 數量與 R093 相同、沒有 DoRA。
- [ ] R099 的判定規則就是計畫 §3.4 登記的條件（測試）；GO 才能啟動 R100（程式檢查）。
- [ ] R099 另外回報三種 persona 的生成價格是否不同（只描述）。
- [ ] R100 的底線 no_call ≤ 20%；利潤只描述。
- [ ] 結果寫入 research wiki 與計畫的執行紀錄。

## Comments
