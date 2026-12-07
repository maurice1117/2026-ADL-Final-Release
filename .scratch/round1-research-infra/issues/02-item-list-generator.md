# 02: Item List 生成器（E2、E3、H1–H3）

**Status:** resolved
**Blocked by:** 01
**平行：** Wave B，可與 03、07、10 同時進行
**Spec：** Marketplace Evaluation Pipeline（stories 46–48）、Implementation Decisions「Item-list generator」

## Objective
以 seed 產生與公開 `items_example.json` 同分布的 item list，建立 Dev（E2、E3）與 Holdout（H1–H3）市場，並把 Holdout 凍結。

## Scope
**包含**
- 生成器：從 `catalog.yaml` 抽樣，依 ITEMS.md 程序：cost = list × U(0.5, 0.7)、value = list × U(1.2, 2.0)、kind 數量 5/5/5/5/4、6 個低品級商品；輸出格式與公開 item 檔相容（`run_economy` 可直接讀）。
- 統計驗證：kind 數量、低品級數量、cost/list 與 value/list 範圍；對公開檔案跑同一驗證作為對照。
- 產生 E2（seed 101）、E3（seed 102）、H1–H3（seed 901–903），並把五份檔案的 hash 寫入 01 的凍結物登記表（H1–H3 標記為 holdout）。

**不包含**：修改 `scenarios/public/` 下既有檔案；執行任何市場。

**檔案歸屬（獨占）**：研究套件的生成器模組、`scenarios/` 下新增的生成檔目錄（不碰 `scenarios/public/`）、凍結物登記表中 item list 的條目。

## Acceptance Criteria
- [x] 同一 seed 產生 byte-identical 的檔案。
- [x] 五份檔案都通過統計驗證；公開檔案也通過同一驗證。
- [x] 以 `run_economy.py --mock-llm --dry-run` 指向 E2 時可正常載入。（見 Comments：本機缺 TA LoRA 權重，改以 TA 的 `build_items_schema` 載入驗證）
- [x] H1–H3 已登記為 holdout，未 opt-in 的 config 使用時被 01 的機制拒絕。
- [x] 生成檔的 hash 已同步記錄到 `refine-logs/EXPERIMENT_TRACKER.md` 的 R003 Notes。

## 所需讀取的文件
- `docs/ITEMS.md`、`scenarios/public/catalog.yaml`、`scenarios/public/items_example.json`
- `configs/economy.yaml`（kinds、quality 區塊）
- `refine-logs/EXPERIMENT_PLAN.md` §4
- Ticket 01 的 registry 介面

## 測試及驗證方式
- pytest：seed 決定性、統計驗證（含刻意造壞的檔案應失敗）、holdout 鎖。
- 手動：一次 mock dry-run 載入 E2，確認無錯誤。

## Comments

### 實作摘要（02 完成）

**位置**：生成器 `adlresearch/itemgen.py`；測試 `tests/test_itemgen.py`（13 項）；生成檔 `scenarios/generated/items_{E2,E3,H1,H2,H3}.json`；登記表 `experiments/frozen_registry.json`（名稱 E2/E3/H1/H2/H3，H1–H3 `holdout: true`）。

**公開介面**（`from adlresearch import itemgen`；`__init__.py` 未改，若要 `from adlresearch import generate_items` 請使用者統一匯出）
- `load_catalog(path) -> [(id, list_price)]`
- `generate_items(catalog, seed) -> dict`；`write_item_list(out, seed, catalog_file, name_in_file=None)`（LF、`indent=1`，同 seed byte-identical）
- `validate_item_list(path, catalog) -> {"ok","errors","stats"}`（kind 5/5/5/5/4、低品級 6 且須有 kind、cost/value 為整數且落在 U(0.5,0.7)／U(1.2,2.0) × list 的四捨五入範圍、value ≥ cost+1、id/價格與 catalog 一致）
- `generate_all(repo_root)`、`freeze_all(repo_root)`（呼叫 `FrozenRegistry.register(..., kind="item_list", holdout=…)`）；`DEFAULT_LISTS = {name: (seed, holdout)}`
- 重新生成指令：`python -c "from adlresearch import itemgen; itemgen.generate_all('.'); itemgen.freeze_all('.')"`（已凍結內容改變會被 registry 拒絕）

**生成程序（ITEMS.md 未規定的選擇）**：以 `random.Random(seed)` 只用 `.random()`；先隨機取 24 個 catalog 商品（保持價格順序）、隨機分配 kind、再於這 24 個中隨機選 6 個低品級（公開檔的 6 個低品級也都在有 kind 的商品內）。對全部 75 個商品抽 cost/value（與公開檔相同，含無 kind 者）。

**統計（對照）**：E1/E2/E3/H1/H2/H3 皆通過驗證；mean cost/list 0.616/0.616/0.621/0.608/0.606/0.604，mean value/list 1.661/1.627/1.616/1.617/1.687/1.568。

**sha256**：E2 `52b6e33e…1151`、E3 `2241d1a0…a03f`、H1 `de2138df…c5b5`、H2 `1b3177c5…4a76`、H3 `523d17e8…d9ad`（完整值在 registry 與 tracker R003）。

**測試指令**：`python -m pytest tests/test_itemgen.py`；全套 `python -m pytest`（全綠）。

### 未解問題
1. `run_economy.py --phase 1 --mock-llm --dry-run` 在本機對**公開 config 本身**也失敗：`agents/_ta/seller/checkpoint has no adapter_model.safetensors`（需 `python scripts/download_ta_loras.py`，非本 ticket 範圍）。因此改用 TA 的 `build_items_schema`（與引擎同一載入路徑）驗證 E2/E3/H1–H3 皆可載入（24 items、6 low-grade）。下載 TA LoRA 後請重跑一次 dry-run 以完整確認。
2. 本機環境曾因 auto-mode 分類器暫時故障延遲，無影響結果。
3. `scenarios/generated/` 與 registry 尚未 commit（依指示不 commit）；H1–H3 一旦 commit 即屬凍結，勿重新生成。
