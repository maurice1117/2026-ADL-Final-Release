# 05: 規劃器 seller 與蒸餾資料產生器（條件式）

**Status:** needs-triage
**Blocked by:** 03；使用者在 R096 之後決定啟動蒸餾；計畫 §3 定稿
**依據：** 計畫 §3（大綱，R096 之後才定稿）

## What to build
- 規劃器 seller（確定性腳本）：只用 seller 看得到的資訊；E1 的價值來自 persona 的價格表；依利得排序上架；依銷量降價。起點是 `tmp/next_phase/sim/sim.py` 的 `PlanSeller`，移進版控並補測試。以執行時註冊的方式加入腳本策略，不改 `adlmarket/`。
- R097 資料集產生器：（a）CPU 模擬器軌跡；（b）R096 中 base model seller 的 context，用規劃器重新標註。persona 帶價格水準參數，標籤隨參數改變。
- 資料品質 gate：沿用 L1 計畫 §5.2 的項目（格式可解析、token 長度、標籤分布、train／val 以市場為單位切分）。

## Acceptance criteria
- [ ] 規劃器在 CPU 模擬器重現 brief §D.0 的方向（0.79 × 價值高於類 B0；0.90 × 價值在議價型 buyer 面前明顯較低）。
- [ ] 標籤只依賴該 context 中 seller 看得到的欄位（測試：遮掉 buyer 價值後標籤不變，E1 表除外）。
- [ ] train 與 val 沒有共用同一個市場的 context（assert）。
- [ ] 具體的樣本數、分層與門檻在計畫 §3 定稿後補進本 ticket，並寫成 assert。

## Comments
