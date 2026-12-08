# 04: Trajectory Analyzer

**Status:** resolved
**Blocked by:** 03
**平行：** Wave C，可與 08、09 同時進行
**Spec：** Trajectory Analyzer（stories 51–58）；`refine-logs/EXPERIMENT_PLAN.md` §7

## Objective
在本機 CPU 上把一個 run 目錄轉成可診斷的表格：逐 turn 紀錄、每 agent-market 指標、失敗分類（F1–F7）與代表性片段，回答 RQ0「base model 失敗在哪」。

## Scope
**包含**
- 讀取 run 目錄（03 的格式）與 manifest，建立逐 turn 表（plan §7.1 全部欄位），並把 agent 對回 variant／replica／persona hash／LoRA hash。
- 每 agent-market 衍生指標（plan §7.2 表格的 seller／buyer 全部欄位：結果、格式、行動經濟、定價、buyer 重複購買與浪費現金、品質、談判、記憶）。
- 規則式失敗標記：F1 格式／no-call、F2 行動浪費、F3 估值錯誤（低於成本賣出／高於價值買進）、F4 狀態追蹤錯誤（重複購買等）、F6 品質／評價處理。
- F5、F7：以固定 seed 每組抽 10 個 agent-market，輸出待人工標註檔；讀回已標註檔併入分類分布。
- 每個失敗類別輸出 3 個代表性 transcript 片段（markdown）。
- CLI：輸入 run 目錄，輸出到指定的分析目錄；輸出為決定性。

**不包含**：錨點分數、bootstrap、匯出摘要（05）。

**檔案歸屬（獨占）**：研究套件的 analyzer 模組與其測試。

## Acceptance Criteria
- [x] 在 03 的 mock fixture 上跑完，產出逐 turn 表、agent-market 指標表、失敗分布、抽樣清單與片段。
- [x] 同一 run 目錄執行兩次，輸出完全相同。
- [x] 人工構造的最小 transcript 情境（no_call、重複購買、高於價值買進、低於成本賣出、低品級交付）各自被標到正確類別。
- [x] 指標欄位涵蓋 plan §7.2 的所有項目；缺資料的欄位明確標為 missing 而非 0。
- [x] 在 mock fixture 上 CPU 執行時間在數分鐘內。

## 所需讀取的文件
- `refine-logs/EXPERIMENT_PLAN.md` §7
- `docs/research/PROBLEM_ANALYSIS.md` §2–§4、§7
- `adlmarket/report.py`、`adlmarket/scoring.py`、`adlmarket/market.py`、`adlmarket/policies.py`（輸出格式、錯誤類型、`no_call` 定義）
- `docs/VISUALIZER.md`
- Ticket 03 的 fixture 與 manifest 對照格式

## 測試及驗證方式
- pytest：以 mock fixture 做整合測試；以手工最小 transcript 做每類失敗的行為測試；決定性測試。
- 對照：抽一個 agent-market，用 `docs/visualizer.html` 檢視，確認指標與畫面一致。

## Comments

### 實作摘要（04 完成）
**位置**：`adlresearch/analyzer.py`；測試 `tests/test_analyzer.py`（10 項）；合成 fixture `tests/fixtures/synthetic_analyzer_run/`（由 `tests/fixtures/make_synthetic_analyzer_run.py` 產生）。未改 `__init__.py`、pyproject、03 的 fixture、TA 引擎。

**合成 fixture 說明**：mock run 沒有 `inference.jsonl`，所以 `synthetic_analyzer_run/` 是**手工合成**（非引擎輸出）：1 個市場、1 seller + 1 buyer + 1 TA，內含 no_call、截斷、JSON 修復、低於成本賣出、重複購買、高於價值買進、低品級交付；`inference.jsonl` 欄位依 `engine._log_call` 的 keep 清單。

### 公開介面（給 05）
- `analyze(run_dir, manifest=None, *, seed=0, annotations=None) -> AnalysisBundle`（manifest 可為 dict／路徑／None＝讀 `run_dir/manifest.json`）。
- `AnalysisBundle`：`.turns`（plan §7.1 全欄位，list[dict]）、`.agent_markets`（§7.2，欄位見 `METRIC_COLUMNS`）、`.labels`（每個被標記的 agent-market×類別一列，含規則與證據 turn）、`.distribution`（variant×role 的 F1–F7 數量與比例）、`.sample`（F5/F7 抽樣表）、`.excerpts`（類別→markdown）、`.summary`、`.write(out_dir)`。
- 輸出檔：`turns.csv`、`agent_markets.csv/.json`、`failure_labels.csv`、`failure_distribution.csv/.json`、`annotation_sample.csv`、`excerpts/F1..F7.md`、`analysis_summary.json`。
- CLI：`python -m adlresearch.analyzer RUN_DIR --out DIR [--seed 0] [--annotations filled.csv]`。
- `read_annotations(path)`；人工標註檔＝填好 `label` 欄（`F5`／`F7`／`none`，可用 `;` 分隔）的 `annotation_sample.csv`；空白＝尚未標註。
- 缺值：JSON 為 null、CSV 為 `missing`。`anchor_score` 一律 missing（05 計算）；`rel_ta_diff`＝raw 減同市場同角色 TA 平均 raw。無 `inference.jsonl` 時 `truncation_rate`／`json_repair_rate`／`output_tokens` 為 missing；無成交時 `turns_before_first_*` 為 missing。F5／F7 在尚無標註時為 missing。

### 規則（常數在模組頂端）
F1：no_call、format 錯誤（bad_args 等）、截斷任一發生；F2：wait＋非格式／非狀態錯誤的被拒行動 ≥25% turn、seller 只掛 <50% 有庫存商品、buyer 全程沒買；F3：seller 低於成本（依 grade 成本）賣出、buyer 單筆價高於事前價值（依持有序位的 utility 表）；F4：重複購買（超出 need 的件數或 `exceeds_need`）、`already_reviewed`／`offer_closed`／`insufficient_cash`；F6：seller 交付 low grade、buyer 收到 low grade 卻未評或評分 >2。`no_stock` 視為搶購競爭，歸 F2 而非 F4。

### 測試指令
```
python -m pytest tests/test_analyzer.py   # 10 passed
python -m pytest                           # 全套全綠
python -m adlresearch.analyzer tests/fixtures/mock_run_p1 --out <dir>   # 約 0.6 秒
```
決定性：同一 run 跑兩次 byte-identical（測試涵蓋）。

### 未解問題
1. 閾值（F2 25%、50%）為初值，未經真實 run 校準，M1a 後應檢討。
2. buyer 的 swap（propose/accept_swap）不計入事前價值序位；本輪 swap 關閉。
3. 未做 `docs/visualizer.html` 人工對照（無瀏覽器步驟），只與 `scores.json`／`final.json` 數值對得上。
4. 事前價值以 trade 序位重建，若 `allow_excess_purchase` 設定改變需再驗證。
5. 未 commit（依指示）。
