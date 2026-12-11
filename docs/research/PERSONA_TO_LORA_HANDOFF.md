# Persona → LoRA 交接（第一批，2026-12-12）

來源：persona／context 主線（計畫 `refine-logs/EXPERIMENT_PLAN.md` §13.12、§13.12.1、§14）。
性質：共享研究資產與限制。不是 LoRA 的訓練計畫；LoRA 的方向仍由 LoRA 研究與使用者決定。
第二批（R046 結果、context 清單與生成）在 R046 完成後補上。

標記：[資料] 實測；[假說] 未驗證；[定義] 既有定義，不改。

## 1. 必須遵守：held-out 保留
- **`runs/R045b`（P-AB 在 seed 0、E1 e0–e2 三個市場的 263 個 focal 決策）整份保留為 LoRA 的 held-out 評估資料。**
  - 不得用於訓練、資料篩選、超參數或 checkpoint 選擇；只在最後評估時讀取。
  - persona 主線同樣不讀它（§14.9；R046 程式會拒絕以 R045b 為來源）。
- R045a、R011 已被 persona 主線用來選擇 persona（R046），**不能**當 LoRA 的 held-out。
- E2、E3、H1–H3 的既有限制不變（§3.3）。

## 2. 失敗分類（buyer，市場自產歷史）
| 類別 | 證據 | 狀態 |
|---|---|---|
| **大量重買**：tick 2 以 qty > 1 買便宜少量商品，之後整場維持 qty > 1 | 12 個 B0 agent-market 中 3 個；surplus −146.6／−31.5／−25.9；P-AB 9/9 為 0 [資料] | 觸發條件、延續機制 [假說]（R046a 檢驗） |
| **抄舊效用值**：購買已不在 `utility_of_next_unit` 的商品，推理文字仍寫該商品的舊效用 | 這類購買中 P-AB 69%、B0 52% 的推理重寫舊值；例：買 P40 後 tick 9–22 仍寫「P40 utility = 21.0」並再買 4 次 [資料] | 來源（自己的推理 vs 固定效用表）[假說]（R046b 檢驗） |
| **缺貨重試**：同一個缺貨商品連續嘗試 | P-AB e1 r3：29 次購買嘗試中 17 次 `no_stock`（P47 5 次）；失敗購買 P-AB 122、B0 102 次 [資料] | 「選 gain 最大」造成搶購 [假說]；離線重播看不到 |
| **token 預算耗盡**：推理太長，回合 8,192 token 用完被強制 wait | P-AB 每次輸出 901–1202 token（B0 519–551），e1 有 6 次 `round_budget_used` [資料] | — |
| （R044／R044b，別人的歷史）買不在表上的商品 D ≈ 0.25；拿掉歷史 D 大降但 B0 大量等待 | §11.6.1、§13.1 [資料] | 單步重播，非自產歷史 |

- E1 的商品都只有第 1 件有效用（216 個商品的 `utility` 長度皆為 1）[資料]，所以在 E1 中 qty > 1 永遠是錯誤。grading 市場是否相同未知。

## 3. 指標與 oracle
- [定義] §11.3 的 V、D、R、R_excl_dup、W、N：`adlresearch/diag.py` 的 `score_generation`、`acc_for`、`metrics_of`。oracle 只用**當前** observation（`utility_of_next_unit`、board、`offers_to_you`、品質折扣）。
  - 限制：單步、近視；不考慮同回合被搶購。**缺貨失敗的購買若選到最佳淨值商品，regret 記為 0** → R、M_miss 會高估搶熱門商品的策略。
- [定義] §4.2 的 M_dup（`wasted_cash`）、M_miss 等：`adlresearch/analyzer.py`。M_dup 被偶發的大量重買主導，單一市場比較不可靠（§13.12 事後檢查）。
- [定義] qty > 1 比例（§13.5）。
- **stale-copy rate**（§14.5，新定義，目前只作描述）：購買了不在當前 `utility_of_next_unit` 的商品，且該商品 ID 出現在實際送出的 prompt 中的歷史 assistant 文字，這類生成所佔比例。
- 缺貨感知的標籤：**尚未定義**，需另行事前登記，不提供。

## 4. 可用資料（現在）
- `runs/R045a`（B0，自產歷史，270 個決策）、`runs/R011`（B0 e0）：`diag.load_contexts` 可精確重建每次送出的 prompt（R044b C0-drift：input_tokens 100/100 相同）。注意第 1 節：它們不能當 held-out。
- `runs/R044`、`runs/R044b`：別人歷史下的單步生成與計分。

## 5. 不提供／不建議
- **P-AB 的完整策略不是驗證過的訓練目標**：市場 surplus 高度不穩定（+0.9／−50.8／+176.7），且有缺貨重試與 token 耗盡的副作用（§13.12）。
- 文獻線索（只讀摘要）：多輪 agent 會模仿自己先前的回覆，context 越長越強；Context Preference Learning 用 DPO 讓模型偏好「短歷史下的回答」（Conversational inertia，arXiv 2602.03664，ICML 2026）。R046b 的 S1（清空自己的推理）與 P-terse 結果可以說明這個方向在本專案的相關性，第二批提供。
