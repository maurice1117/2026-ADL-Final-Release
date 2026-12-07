# 07: 資料前處理

**Status:** ready-for-agent
**Blocked by:** 06
**平行：** Wave B，可與 02、03、10 同時進行
**Spec：** Data Preprocessing（stories 11–18）；`refine-logs/EXPERIMENT_PLAN.md` §4、§6.3

## Objective
把驗證過的官方軌跡轉成可直接 SFT 的 seller／buyer 資料集，且只做格式層面的處理，使 B2 與 B0 的差異只來自「官方資料本身」。

## Scope
**包含**
- 依 role 切成 seller、buyer 兩份。
- 決定性 95/5 train/val 切分（seed 0）；若 06 稽核顯示 `id` 可推得 episode，則按 episode 分組切分，否則按記錄切分並在統計中註明。
- Tool-call 格式轉換：僅在稽核顯示與 `qwen3_coder` 不符時啟用（設定旗標控制），轉換次數寫入統計。
- 超長樣本：保留 system prompt，從前端依 turn 邊界截斷到 max_len（由設定提供，預設依 M0 的 P95，上限 16k）。
- Loss mask 只覆蓋 assistant token。
- 輸出統計（保留／截斷／丟棄數、每樣本 token 數）與 data hash。

**不包含**：任何策略過濾、改寫、重新加權、自產資料（Out of Scope）。

**檔案歸屬（獨占）**：`training/` 下的前處理模組與其測試（不修改 06 的載入／稽核模組介面；若需要調整，在本 ticket 內一併完成並更新 06 的測試）。

## Acceptance Criteria
- [ ] 相同輸入與設定產生相同的 data hash。
- [ ] 同一 episode 的記錄不會同時出現在 train 與 val（啟用分組時）。
- [ ] 截斷後每個樣本長度 ≤ max_len，且起點落在 turn 邊界、system prompt 保留。
- [ ] Loss mask 中非 assistant token 全為忽略值。
- [ ] 格式轉換旗標關閉時，輸出的 assistant 內容與原始資料逐字相同。
- [ ] 不含任何依 outcome 或策略的過濾邏輯。

## 所需讀取的文件
- `.scratch/round1-research-infra/spec.md`（Data Preprocessing、Out of Scope）
- `refine-logs/EXPERIMENT_PLAN.md` §4、§5 Gate、§6.3
- Ticket 06 的稽核報告格式（以及 R002 的實際稽核結果，若已有）
- `adlmarket/policies.py`（推論時的 6-turn history 呈現方式，作為截斷參考）

## 測試及驗證方式
- pytest（CPU、小型 fixture + Qwen tokenizer 或可替代的小 tokenizer）：hash 決定性、分組切分無洩漏、截斷邊界、loss mask、轉換開關。
