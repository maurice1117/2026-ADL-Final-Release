# 02: R081 資料集建構與品質檢查（CPU）

**Status:** resolved（2026-12-12，G-B = PASS，Q9 列為限制）
**Blocked by:** 01（G-A 不是 STOP）
**依據：** 計畫 §3.2–3.3、§4.2、§5

## What to build
- 新模組 `adlresearch/l1data.py`，CLI：`build`（樣本、標籤、persona 分配、切分、Q3/Q4/Q7/Q8/Q9、分布報告）與 `tokcheck`（需要 Qwen3.5-4B tokenizer：Q1、Q1b、Q2、Q5、Q6、token 統計）。
- training-label oracle（qty = 1 候選、平手規則、best ≤ 0 → wait）；與 evaluation oracle 分開。
- target：純 tool call、content 為空、無 `private_state`。
- persona：分層確定性輪替（B0、P-AB、P-AB′），每個 context 一次。
- 輸出 `train.jsonl.gz`、`val.jsonl.gz`、`quality.json`、`quality.md`、manifest。
- 不得讀 R045b、E4 或任何 economy 生成。

## Acceptance Criteria
- [ ] training-label oracle：qty > 1 offer 不會成為標籤；平手規則確定（測試）。
- [ ] 標籤經 `score_generation` 為 valid 且非 D（Q4a 全部通過，或回報）。
- [ ] persona 分配：同一輸入兩次執行結果相同；每層三個 persona 數量差 ≤ 1（測試）。
- [ ] Q8：train／val 市場不相交（測試）。
- [ ] Q1 在替換 persona 前檢查；Q1b 在替換後（程式順序與測試）。
- [ ] Q5：labels 非 −100 的 token 解碼後等於 target completion。

## Comments
- 2026-12-12：`build` 完成（`runs/R081/`）。Q3 round trip、Q4a、Q4b、Q8 全部通過；Q4c：label 在 evaluation oracle 下 regret > 0 為 0 / 1195；Q7 去重 11；無法驗證排除 0。train 887、val 297。
- **G-B = STOP（Q9）**：train bulk 36 < 50（stale 242、wait 24 通過）。bulk 集中在 2 個 agent-market（R011 B0_r3 占 78%）。依計畫停止並回報；不用 E4 補。
- `tokcheck`（Q1、Q1b、Q2、Q3 rendered、Q5、Q6、token 數）尚未執行：本機沒有 Qwen3.5-4B tokenizer 與 transformers。
- 2026-12-12：使用者選 (a)，維持切分、bulk 36 登記為限制（計畫 §13.3）。以 `--accept-q9` 重跑 build，資料集 hash 不變；G-B = PENDING（等 tokcheck）。
- 2026-12-12：tokcheck 第一次 INVALID（Q1 5 筆）：`raw_arguments` 在事件紀錄被截在 500 字元，R011 `ta_buyer_p2` tick 25–29 的 `private_state` 無法還原。新增 `truncated_in_window` 排除規則（資料完整性，與結果無關），排除 5 個 context 後重跑：G-B PASS。train 882（14.87M token）、val 297（5.10M token）。
