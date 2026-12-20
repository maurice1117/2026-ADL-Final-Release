# 10: R091–R094 收尾行為修正（DAgger 式補資料）

**Status:** done（2026-12-20）：R092 G-B PASS（G-0 67）、R093 4.431 GPU-h、R094 G-1 GO、R093a／b 底線通過且市場收尾不再亂買（計畫 §7.8 結果）；Champion 由使用者決定
**依據：** 計畫 §7.8；§14.4「R088 損失拆解」
**使用者決定（2026-12-17）：** 核准寫程式、E7 只當訓練資料、L1 上限 33.0（使用者自己改 lab_caps.yaml）

## 問題
R088 在收尾情境（看板上已沒有正 surplus 選項）38 次中只 wait 1 次，買效用 0 的商品 34 次，每個 L1 buyer 平均損失 $15.9。訓練資料幾乎沒有收尾範例（24 筆 wait 中只有 4 筆是收尾）。

## 使用者決定
- 2026-12-17：收尾集的 gate 指標改用 D_gen（每次生成中錯誤購買的比例），原因見計畫 §7.8 修訂。

## 實作（核准後）
- [x] E7：`l1dagger make-e7`，itemgen seed 107，`sha256:01b43c24…7212`，登記 holdout false（只做訓練資料）
- [x] `experiments/R091a–d_l1_collect.yaml`（`l1dagger make-configs`／`check`）：E7 seed 0–3，L1 = R088，B0 另一組席位
- [x] `l1data --add-runs`（R092）：只收 R088 席位、只接受 E7 的 R091 run（拒絕 E4–E6、R045b）；Q10 = R088D 的列原封不動；G-0 收尾 wait ≥ 20（不足 STOP）
- [x] `sft_run --mode dagger`（R093，只接受 G-B PASS 的 R092）
- [x] `adlresearch/l1endgame.py`（R094）：主評估 {B0, R088, R093}＋收尾集 108 個 {R083, R088, R093} = 2,052 次生成；收尾集 precheck 檢查訊息數與 token 數（需要 tokenizer）；gate 用 D_gen
- [x] `l1market --study R093`（`make-r093`、`check` 要求 R094 GO、`analyze` 對 R088e／f 並列收尾行為）
- [x] 測試：`tests/test_l1dagger.py`、`tests/test_l1endgame.py`、`test_l1market.py`／`test_l1_gate2.py` 增補
- [x] runbook §7k
