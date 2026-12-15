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
    - **預算上限兩處一致：** `experiments/lab_caps.yaml` 只有使用者能改；使用者提高上限後，給出的啟動或 `--resume` 指令裡的 `--budget-gpu-h` 必須和新上限一起調整，交出去前逐一核對兩處數字。只改一處會讓 run 一啟動就停，還被記一筆啟動時數（2026-12-10 R044 第二段實際空跑 0 筆、記 0.167 GPU-h）。
16. 寫程式與測試時：
    - **預期值用程式算：** 測試裡的預期數值先用 Python 算出來，再寫進測試，不能手算；推導方式寫在測試的註解或 docstring。
    - **bug 修正附回歸測試：** 每個 bug 修正（包括其他 session 回報的）都要附一個修正前會失敗的測試，不能只改程式。
    - **spec 數字寫成 assert：** spec 或 ticket 寫明的數字（步數、分層數量、門檻、LoRA target modules 數量等），要在 dry-run 或測試裡寫成 assert。實際結果不符時，先停下來說明差異、判斷哪一邊錯，交給使用者決定；不能改測試去配合結果，也不能只在收尾時附帶一句。
    - **測試範圍依改動大小分級：**
      - **局部改動**（文件、註解、單一模組內的小修正，不動其他模組會呼叫的介面）：只跑受影響的測試檔，例如 `pytest training/tests/test_memory.py`，不必跑全套。
      - **完整 pytest**：commit 之前、ticket 收尾、或改動到共用介面／跨模組行為時，必須跑完整 pytest 並通過。
      - 不確定屬於哪一級時，按完整 pytest 處理。
      - 無論哪一級，都要等測試跑完、看到結果才能收尾；測試還在跑時不能收尾。
17. 跟使用者協作時：
    - **平行 agent 先問：** 要同時開超過 2 個 sub-agent 或 review agent（尤其是大型分支的 code review）之前，先估計範圍（檔案數、行數）並徵求使用者同意，避免耗盡額度。
    - **請使用者動手前先說明：** 請使用者執行某個步驟（例如填 checklist、標 gold 標籤）之前，先用一兩句話說明那是什麼、為什麼要做、要用哪個檔案或指令。
