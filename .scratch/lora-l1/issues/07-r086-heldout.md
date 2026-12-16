# 07: R086 R045b 一次性評估（GPU，⛔ 待授權）

**Status:** 工程準備完成（2026-12-16）；等週六凍結，**未授權讀取 R045b**
**Blocked by:** 最終候選 adapter 凍結（週六），使用者授權
**依據：** 計畫 §7.6、§7.6a

## What to build
- 讀 R045b 一次：263 個 focal 決策 × {B0, 候選} × k = 2 = 1,052 次生成，結果只報告。
- 沒有凍結紀錄時，程式拒絕執行。
- 執行後寫入「已讀取」紀錄，之後再執行就拒絕。

## 2026-12-16 使用者指示
- 同意進行工程準備，但暫不凍結交付模型，也不授權讀取 R045b。凍結延到本週六。R083 暫定為 Champion，之後可能被取代。
- 現階段只做以下工程準備：
  - 評估程式、專用執行模式；
  - adapter／evaluator hash 驗證；
  - one-shot manifest 與防止重複執行；
  - synthetic 測試；
  - 預先登記指標、判讀規則與報告格式；
  - 中斷與故障時的恢復規則。
- 禁止以任何形式讀取 R045b。
- 程式不得寫死 R083。

## 完成內容
- `adlresearch/l1heldout.py`：
  - 指令：`freeze`、`verify`、`estimate`、`run`（含 `--resume`／`--reissue`）、`summarize`。
  - 候選 adapter 只從 `experiments/R086_freeze.json` 讀取。
- `tests/test_l1heldout.py`：18 個測試。「R045b」是 `tests/fixtures/diag/run` 的 synthetic 副本，測試沒有讀真正的 R045b。涵蓋：
  - 登記數字 assert：263／2／1,052、P-AB、infra 1%、重試 2 次；
  - 原始碼裡沒有 R083 的 hash 或路徑；
  - 凍結 → 驗證；改了程式、adapter、persona 都會被找出並列出；
  - CRLF 不影響 hash；凍結檔只寫一次；
  - 一次性規則的完整判斷表；
  - 讀 R045b 之前的拒絕，以 monkeypatch 確認沒有開啟 R045b；
  - 中斷 → resume → 報告 → 關閉；
  - 工程失敗時指標不顯示，`--reissue` 只允許同一個候選；
  - persona 不符或 focal 數不符時，在任何生成之前停止；
  - 寫到一半的最後一行、檔案中間的損毀；infra 重試上限。
- 計畫 §7.6a：預先登記全文。

## 凍結當天的步驟（週六）
1. 使用者決定交付的候選與決定原文。
2. 本機執行 `freeze`，commit 並 push。
3. runbook 補 §7i（實驗室指令）。
4. 使用者批准 R086 與宣告的 GPU-h。
5. 上實驗室：preflight → `verify` → `run`。
