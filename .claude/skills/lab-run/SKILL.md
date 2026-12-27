---
name: lab-run
description: 產生給使用者到實驗室 RTX 3090（助教電腦，Windows + WSL）執行的指令清單：開新 run、--resume 續跑、gate、打包回傳。交出指令前逐項核對 AGENTS.md 第 13–15 條與預算旗標。Use when the user asks for lab commands, "上實驗室跑", resume a run on the 3090, or any runbook-style command list for the lab machine.
argument-hint: <RUN id，例如 R082b；可加 resume / gate / pack>
---

# /lab-run：實驗室 3090 指令清單

目標：使用者貼一次就能跑，不用回貼錯誤再來一輪。每一次 GPU 失敗啟動都會記到帳本（R044 空跑 0 筆也記了 0.167 GPU-h）。

參數：`$ARGUMENTS`（RUN id 和意圖）。缺 RUN id 就先問。

## 1. 先查清楚（本機做，不給使用者任何指令之前）

逐項查，把結果列成一張核對表，放在指令清單前面給使用者看：

| # | 檢查 | 怎麼查 | 不過時 |
|---|---|---|---|
| C1 | 這個 run 的 runbook 段落與計畫 | `docs/research/LAB_3090_RUNBOOK.md` 對應章節；計畫在 `refine-logs/` | 沒有段落就先寫 runbook，不要憑記憶組指令 |
| C2 | 指令用到的程式已 commit 且 push | `git status --short`、`git log fork/<branch> -1`；需要時 `git push fork <branch>` | 沒 push 就不能給指令；工作樹裡別的 session 的改動不要順手 commit |
| C3 | 完整 commit sha | `git rev-parse HEAD`（要 push 過的那個） | 指令裡一律寫完整 40 字元 sha |
| C4 | run 是否已存在 | 本機 `runs/<RUN>/manifest.json`；使用者上次回報；不確定就**先請使用者在實驗室跑 `ls runs/<RUN>/manifest.json`** | 已存在 → 用 `--resume`，不要重新開跑 |
| C5 | 里程碑上限 | `experiments/lab_caps.yaml` 該 milestone 的值（**只有使用者能改**，不夠就停下回報，不要自己改） | milestone 沒列 → 請使用者加，寫明要加哪一行 |
| C6 | 預算旗標和上限一致 | 該模組的 `--budget-gpu-h` 或 `sft_run --declared-gpu-h`（`grep -n "budget-gpu-h\|declared-gpu-h" adlresearch/*.py`）；**一律明寫，不靠預設值**（預設值是舊上限） | 宣告值 + 已用時數 > 上限 → 會被拒絕還記時數；先算清楚 |
| C7 | 已用時數 | 本機 `python -c "from adlresearch.budget import ledger_summary; print(ledger_summary('runs'))"`；本機 runs 可能比實驗室舊，以使用者回傳的 manifest 為準 | 剩餘不夠 → 停下回報 |
| C8 | 分段 gate | AGENTS.md 第 13 條：預估 > 約 2 GPU-h 要寫「分段 gate：有／無，及理由」，有 gate 要在看結果前登記 | 計畫裡沒寫 → 先補計畫，不給指令 |
| C9 | 需要帶過去的資料 | runbook 對應章節（例如 R081 資料集） | 列在指令最前面，說明怎麼帶 |
| C10 | 這個 run 的 CPU smoke | 該模組自己的 dry-run（`--dry-run`、`--dry-run-only`、`validate`、`prepare`，見 runbook 該節）。**先在本機用真實資料跑一次**，看一筆完整重建的樣本，數量和計畫對得起來 | 本機 dry-run 不過就不給指令；模組沒有 dry-run 就寫明「無 CPU smoke」和理由 |

## 2. 指令清單的固定結構

每段標明**在哪台機器執行**，不同機器不放同一個程式碼區塊（AGENTS.md 第 15 條）：

1. **本機 PowerShell**（只有需要時）：push、打包要帶過去的資料。
2. **實驗室 WSL bash — 更新程式碼**：
   ```bash
   cd ~/adl && source .venv/bin/activate
   git fetch origin && git checkout <完整 sha> && git log --oneline -1
   ```
   - remote 是 `origin`，不是本機的 `fork`；不要 `git pull`（detached HEAD）。
3. **實驗室 WSL bash — preflight，請使用者貼回**：
   ```bash
   python -m adlresearch.preflight --mode <eval|sft> --sha <完整 sha> --run <RUN> --expect <new|resume> \
       --milestone <milestone> --budget-gpu-h <宣告值> --smoke
   nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
   ```
   - 後面那排旗標是這次啟動專用的檢查，都不寫 manifest、不記時數：`sha`（HEAD 是不是指令裡的 commit）、`run_state`（`--expect new` 但 run 已存在、或 `--expect resume` 但找不到，都 FAIL）、`budget`（宣告值＋實驗室帳本已用 vs 實驗室那份 `lab_caps.yaml`；resume 時不重複算這個 run 自己的時數）、`cuda_smoke`（GPU 上一次 512×512 的 forward＋backward，幾秒）。`--budget-gpu-h` 的數字要和第 4 段執行指令的旗標**同一個**。
   - `dist_info` FAIL＝site-packages 有兩份同名 `*.dist-info`；WSL 上另外會列 `desktop`（Windows 桌面路徑在不在）。
   - 先停在這裡等使用者回貼。有 FAIL 或殘留 `VLLM::EngineCore` 時，照 runbook「常見問題」處理：先 `ps -o pid,ppid,etime,cmd -p <PID>` 確認沒有別的實驗在跑才 `kill <PID>`，不用 `pkill`；多份 `*.dist-info` 用 `pip install --force-reinstall --no-deps "<pkg>==<ver>"`，不用 `pip install -e .`。
   - 3090 同時接螢幕時，已用顯存要低於約 3 GB（runbook §0 第 4 點）。
4. **實驗室 WSL bash — CPU smoke（C10 的同一個 dry-run，在實驗室的資料上再跑一次）**：不碰 GPU、不記時數。寫明應該看到什麼（例如 `seats OK: 8 markets/8 economy`、step 數、樣本數），數字不符就停下回貼。
5. **實驗室 WSL bash — 執行**：照 runbook 該節的指令，預算旗標明寫（C6），新 run 或 `--resume` 依 C4。長時間的 run 放進 tmux，並寫明 `tmux attach -t <名稱>`。
6. **實驗室 WSL bash — 打包並複製到 Windows 桌面（不能省略，AGENTS.md 第 14 條）**：
   ```bash
   python -m adlresearch.sync pack runs/<RUN> --out ~/adl_return_<RUN>.tar.gz
   DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
   cp ~/adl_return_<RUN>*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_<RUN>*.tar.gz
   ```
7. **回本機之後**：`python -m adlresearch.sync unpack adl_return_<RUN>.tar.gz --runs-dir runs`，以及要重跑的分析指令。

另外寫明：
- 預估時數、宣告值、上限、已用、剩餘（一行算式）。
- 停止條件與看到什麼要貼回（gate 判定檔路徑、manifest、錯誤的最後 30 行）。
- GO／NO-GO／INVALID 各自的下一步（有 gate 時）。

## 3. 交出去前最後核對

先把整份指令清單存成檔案（放 scratchpad，不進 repo），跑 lint；有 FAIL 就修到沒有再交：

```powershell
.venv-cpu\Scripts\python.exe -m adlresearch.lab_lint <指令清單.md> --sha <完整 sha> --milestone <milestone> [--resume-run <RUN>]
```

lint 只讀程式碼區塊，會擋：`git fetch fork`、`git pull`、不是完整 sha 的 `git checkout`、`pkill`、`pip install -e`、只複製到 `~/Desktop`、`sync pack` 之後沒有複製到 Windows 桌面、GPU 指令排在 preflight 前面、預算旗標沒寫／兩處數字不同／超過上限、sha 不在 `fork/` 的遠端分支上。本機 `runs/` 可能比實驗室舊，所以預算以實驗室 preflight 的 `budget` 那一行為準。

lint 查不到的，逐條人工確認：

- [ ] 核對表 C1–C10 都有結果，沒有「應該」「大概」。
- [ ] 指令裡沒有 `git fetch fork`、`git pull`、`~/Desktop`（除了 fallback）、`pkill`、`pip install -e .`。
- [ ] sha 是完整的，而且 `git branch -r --contains <sha>` 看得到 `fork/...`。
- [ ] 預算旗標有明寫，數字和 `lab_caps.yaml`、帳本算得起來。
- [ ] 已存在的 run 用 `--resume`。
- [ ] 打包＋複製到 Windows 桌面在最後一段。
- [ ] preflight 的 `--budget-gpu-h`、執行指令的預算旗標、`lab_caps.yaml` 三個數字對得起來。
- [ ] CPU smoke（C10）本機跑過，而且排在 GPU 指令前面。
- [ ] 每個程式碼區塊只屬於一台機器，標題寫明位置。

跑完之後有新踩到的坑，補進 runbook「常見問題」（附日期與 run id）。
