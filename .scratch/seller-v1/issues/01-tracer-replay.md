# 01: Seller 重播的最小可行路徑（CPU）

**Status:** resolved
**Blocked by:** None (can start immediately)
**依據：** 計畫 §2、§3、§4、§6（工程檢查）、§9

## What to build
- 研究者可以在本機只用 CPU，對 R010 跑一次完整的 seller 重播流程（替身生成器取代 GPU），拿到一份最簡 summary。
- 從 R010 的 events 重建 3 個 B0 seller 的全部 90 個 context。重建方式依 R010 的 engine 行為：6 turn 視窗、`private_state`、`last_result`；歷史中的 `private_state` 引數依 `engine` 規則處理。
- 為 S1（B0 原檔）、S2a、S2b 組出 system prompt，只替換 persona 段落。工具清單依 phase 1 的 channel 設定重建。
- 依計畫 §4 標記 context 分組：G-all、G-unlisted、G-late、G-loop。
- 以替身生成器產生結果，計算 M1（計畫 §5.1）並輸出 summary。
- 用 import 方式重用 `adlresearch.diag` 與 `adlresearch.replay46` 的既有函式（例如 `generate_one`、`replace_persona`、`check_source`），**不修改**既有模組。程式寫成新模組。

## Acceptance criteria
- [x] 重建的訊息數和錄到的 `prompt_messages` 相同：90/90（計畫 §6）。
- [x] 分組數量：G-all 90、G-unlisted 57、G-late 36、G-loop 12（計畫 §4）。
- [x] S2a、S2b 的 persona hash 和 `frozen_registry.json` 的 `sr_s2a`、`sr_s2b` 相同，不一致就拒絕執行；S1 和 B0 原檔逐字相同。
- [x] 以 R045b 為來源時拒絕（測試）；不讀 `runs/R045_analysis/`、`tmp/r045_smoke/`。
- [x] 替身生成器跑完 90 × 3 × 4 = 1,080 筆，M1 在構造的已知答案上正確（測試）。
- [x] 不修改 `adlmarket/`、`diag.py`、`replay46.py`、L1 相關檔案、`agents/`、`lab_caps.yaml`。

## Comments

2026-12-13（Sonnet）：完成。`adlresearch/seller_replay.py`、`tests/test_seller_replay.py`（9 個測試全過）。
- 本機 R010：重建 90/90，訊息數與 `prompt_messages` 全同；分組 G-all 90／G-unlisted 57／G-late 36／G-loop 12，G-unlisted 的 tick 範圍與計畫 §4 完全一致；錄到的 stock-0 行動 15 次，與計畫一致。
- 替身生成器跑完 1,080 筆；M1 在構造的已知答案上為 0.5／0／1（S1／S2a／S2b）；resume 不重複生成。
- persona：S2a、S2b 對 registry 驗 hash，不符即拒絕；S1 = B0 原檔；S1 ⊂ S2a ⊂ S2b；三者也和計畫 §3 程式碼區塊逐字相同。§5–§6 的 sha256 在測試中驗證沒變。
- 工具清單：board、dm、seller_room 開，certification 關（`seller_tools()`）。**input_tokens 的 token 預檢本機無 transformers，無法驗證；留到 04（實驗室）。**
- 「從未掛價」定義：該 agent 先前有 `set_price` 且 `result.ok` 的商品；R010 上得到 57，與計畫相符。
