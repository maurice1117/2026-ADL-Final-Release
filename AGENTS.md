# Research Engineering Principles

1. 所有模型優化必須基於現有實驗證據、可解釋的研究假設或經查證的相關文獻。
2. 在提出新的訓練方法之前，必須先分析目前模型的失敗行為。
3. 在進行使用者不熟悉的新技術之前，必須先向使用者解釋原理、適用情境、限制及預期改善機制，並確認使用者理解。
4. 所有實驗必須記錄 Hypothesis、Baseline、Variables、Metrics、Compute Budget、Success Criteria 與 Stage Gate（見第 13 條）。
5. 優先執行低成本的 Pilot Experiment，再決定是否投入完整訓練。
6. 禁止在未經使用者同意的情況下，自動進行大量超參數搜尋、付費運算或無上限的實驗迭代。
7. 每次實驗完成後，必須區分已驗證的事實、可能的解釋及尚未回答的問題。
8. 成功與失敗的實驗皆必須更新至 Research Wiki。
9. 當現有方法陷入瓶頸時，應重新進行文獻研究，而非持續盲目調整參數。
10. 保留獨立測試環境，避免反覆使用最終測試資料進行模型選擇。
11. Agent 負責擴張研究廣度與執行效率；使用者保留研究方向、技術選擇及資源分配的最終決策權。
12. 正式跑模型會在 Colab 上進行，因此要上 Colab 的實驗都寫成 notebook，避免上傳過大的程式包。
13. 預估超過約 2 GPU-h 的實驗，計畫中必須寫明「分段 gate：有／無，及理由」。
    - 有 gate 時，要在看任何結果之前登記：先跑哪一段、比較對象、門檻、GO／NO-GO／INVALID 後各自的下一步。
    - 門檻沿用既有指標定義與門檻，不為 gate 另設新門檻。
    - 只適用於「前段資料之後可接續使用」且「有便宜又敏感的機制指標可對照」的實驗；只能靠高雜訊指標（如 surplus）判斷、或預期效果小的實驗，寫「無」並說明。
    - gate 只決定是否繼續投入資源：GO 不代表有效，NO-GO 不代表無效，都不能寫成研究結論；工程問題判 INVALID，修好後重跑。
    - 確認性實驗不得因「看起來有效」提早停止；最多只能事先登記「無效就停」（futility stop）。
14. 凡是在助教電腦（實驗室機：Windows 上的 WSL Ubuntu，使用者 `oplab`）上跑的流程，打包回傳壓縮檔（`adl_return*.tar.gz` 等）之後，最後一步必須把所有壓縮檔複製到該機的 **Windows 桌面**，方便使用者從檔案總管取回：
    ```bash
    DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
    cp ~/adl_return_<RUN>*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_<RUN>*.tar.gz
    ```
    - WSL 的 `~/Desktop` 是 Linux 端資料夾，Windows 檔案總管看不到（2026-12-13 R082 實際踩到）；所以先用 `/mnt/c/Users/oplab/Desktop`，只有它不存在時才退回 `xdg-user-dir DESKTOP`（純 Ubuntu、中文介面可能是 `~/桌面`）。
    - 用 `cp` 不用 `mv`，家目錄保留一份原檔。
    - 撰寫 runbook 或給使用者的指令清單時，這一步要寫在流程最後，不能省略。
15. 給使用者到實驗室機（助教電腦）上執行的指令清單，交出去之前必須先確認兩台機器的狀態，避免使用者反覆回貼錯誤輸出：
    - **先 push：** 指令會用到的 commit 必須先 push 到 fork（本機 remote 名稱是 `fork`；實驗室機的 repo 是從 fork clone 的，**remote 名稱是 `origin`**，給實驗室的指令一律寫 `git fetch origin`，不能照抄本機的 `fork`），確認 push 成功後才給指令，並寫明要用的完整 commit sha。
    - **不要 pull：** 實驗室機的 checkout 固定在某個 commit（detached HEAD），`git pull` 會失敗；更新一律寫成 `git fetch` 再 `git checkout <完整 sha>`。
    - **先查 run 狀態：** 給「開始新 run」的指令前，先確認該 run 是否已經存在（例如 `runs/<RUN>/manifest.json`）；已存在就改用 `--resume`，不確定時先請使用者回報狀態。
    - **先查實驗室環境：** 要用 GPU 的 run，第一段指令先跑 preflight 並請使用者貼回；常見阻擋是上一次 run 殘留的 `VLLM::EngineCore`（先查 PPID、確認沒有別的實驗在跑才 `kill <PID>`，不用 `pkill`），以及 site-packages 殘留多份 `*.dist-info` 造成版本誤判（刪多的那份、`pip install --force-reinstall --no-deps` 固定版本，不用 `pip install -e .`）。細節見 `docs/research/LAB_3090_RUNBOOK.md`「常見問題」。
    - **標明在哪台機器執行：** 每段指令都要標出執行位置（本機 PowerShell／實驗室 Windows PowerShell／實驗室 WSL bash），不同位置的指令不能放在同一個程式碼區塊。
