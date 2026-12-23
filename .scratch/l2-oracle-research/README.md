# L2 Oracle Research（Task A）— CPU 分析腳本與輸出

報告：`refine-logs/L2_ORACLE_RESEARCH_BRIEF_01.md`

規則：只讀 R010、R011、R045a（開發）與 R085a、R085b（只描述）；腳本以名稱拒絕 R045b、R045_analysis。
不修改任何共用程式；只 import `adlresearch.diag`、`adlresearch.l1audit` 的唯讀函式。

在 repo 根目錄執行（需要 `.venv-cpu`，有 numpy）：

| 腳本 | 內容 | 輸出 |
|---|---|---|
| `stockout_analysis.py` | 每次購買嘗試的特徵、缺貨分層（B）、替代動作（C）、觀察性比較（D）、期末狀態、logistic（只用開發資料、leave-one-market-out）、oracle 變體直接法比較 | `out/attempts.csv`、`out/agent_markets.csv`、`out/summary.json` |
| `binding_analysis.py` | 期末現金、剩餘正淨值（每商品取最佳 listing）、no_stock 與 surplus 的 ρ、R085 中與同組副本同步搶貨 | `out/binding.json` |
| `tie_price_analysis.py` | 缺貨時是否有「淨值不低於、庫存更多」的 listing；label oracle 的平手；價格隨回合 | `out/tie_price.json` |
| `imitation_gap.py` | 各組與 training-label oracle 的一致率、R regret、被庫存支配的比例 | `out/imitation_gap.json` |
| `dominated_nostock.py` | 缺貨率 × 是否與 oracle 一致 × 是否被庫存支配 | `out/dominated_nostock.json` |
| `qv_sensitivity.py` | 品質因子（0.586）的敏感度與各市場低品級比例 | `out/qv_sensitivity.json` |
| `toy_allocation_sim.py` | 玩具配置模型（只說明接續價值，不是證據；不使用引擎） | `out/toy_sim.json` |

```
.venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/stockout_analysis.py
.venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/binding_analysis.py
.venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/tie_price_analysis.py
.venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/imitation_gap.py
.venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/dominated_nostock.py
.venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/qv_sensitivity.py
.venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/toy_allocation_sim.py   # 約 3 分鐘
```

注意：`summary.json` 的 `T_*.mean_UB_lost_ticks_$` 把同一商品的多個賣家重複計算，以 `binding.json` 的 `mean_sum_affordable` 為準（報告 §4.3）。
