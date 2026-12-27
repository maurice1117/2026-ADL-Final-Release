# Research Engineering Principles

條號被 spec、runbook 與程式碼引用（例如「AGENTS.md #13」），不要重新編號。

## 研究方法

1. 模型優化必須基於實驗證據、可解釋的研究假設或查證過的文獻。
2. 提出新的訓練方法之前，先分析目前模型的失敗行為。
3. 使用者不熟悉的新技術，先解釋原理、適用情境、限制與預期改善機制，確認使用者理解後才進行。
4. 每個實驗都要記錄 Hypothesis、Baseline、Variables、Metrics、Compute Budget、Success Criteria 與 Stage Gate（見第 13 條）。
5. 先跑低成本的 pilot，再決定是否投入完整訓練。
6. 未經使用者同意，不做大量超參數搜尋、付費運算或無上限的實驗迭代。
7. 實驗完成後，分開寫已驗證的事實、可能的解釋、尚未回答的問題。
8. 成功與失敗的實驗都要更新到 Research Wiki。
9. 方法陷入瓶頸時重新做文獻研究，不盲目調參數。
10. 保留獨立測試環境，不反覆用最終測試資料選模型。
11. Agent 負責擴張研究廣度與執行效率；研究方向、技術選擇與資源分配由使用者決定。
12. 正式訓練在 Colab 上跑，要上 Colab 的實驗寫成 notebook，不上傳過大的程式包。

## 分段 gate

13. 預估超過約 2 GPU-h 的實驗，計畫中必須寫明「分段 gate：有／無，及理由」。
    - 有 gate 時，在看任何結果之前登記：先跑哪一段、比較對象、門檻、GO／NO-GO／INVALID 各自的下一步。
    - 門檻沿用既有的指標定義與門檻，不為 gate 另設。
    - 只有「前段資料之後可接續使用」而且「有便宜又敏感的機制指標可對照」的實驗才設 gate。只能靠高雜訊指標（如 surplus）判斷、或預期效果小的實驗，寫「無」並說明。
    - gate 只決定是否繼續投入資源。GO 不代表有效，NO-GO 不代表無效，都不能寫成研究結論。工程問題判 INVALID，修好後重跑。
    - 確認性實驗不得因為「看起來有效」提早停止，最多只能事先登記「無效就停」（futility stop）。

## 實驗室機（助教電腦：Windows 上的 WSL Ubuntu，使用者 `oplab`）

產生實驗室指令清單時使用 `/lab-run`（`.claude/skills/lab-run/SKILL.md`），裡面有完整的核對表；細節與常見問題見 `docs/research/LAB_3090_RUNBOOK.md`。

14. 打包回傳壓縮檔（`adl_return*.tar.gz` 等）之後，流程的最後一步必須把壓縮檔複製到該機的 **Windows 桌面**；runbook 與指令清單都不能省略這一步。
    ```bash
    DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
    cp ~/adl_return_<RUN>*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_<RUN>*.tar.gz
    ```
    - WSL 的 `~/Desktop` 在 Windows 檔案總管看不到，所以先用 `/mnt/c/Users/oplab/Desktop`，不存在才退回 `xdg-user-dir DESKTOP`。
    - 用 `cp` 不用 `mv`，家目錄保留原檔。
15. 給使用者到實驗室機執行的指令清單，交出去之前先確認兩台機器的狀態：
    - **先 push：** 指令用到的 commit 先 push 到 fork 並確認成功，指令裡寫完整的 commit sha。本機的 remote 叫 `fork`，實驗室機的 remote 叫 `origin`，給實驗室的指令一律寫 `git fetch origin`。
    - **不要 pull：** 實驗室機是 detached HEAD，更新一律寫 `git fetch` 再 `git checkout <完整 sha>`。
    - **先查 run 狀態：** 開新 run 之前確認它是否已存在（例如 `runs/<RUN>/manifest.json`）。已存在就用 `--resume`，不確定就先請使用者回報。
    - **先查環境：** 要用 GPU 的 run，第一段指令先跑 preflight 並請使用者貼回。殘留的 `VLLM::EngineCore` 要先查 PPID、確認沒有別的實驗在跑才 `kill <PID>`，不用 `pkill`。site-packages 有多份 `*.dist-info` 時，刪掉多的那份，再用 `pip install --force-reinstall --no-deps` 固定版本，不用 `pip install -e .`。
    - **標明執行位置：** 每段指令標出在哪裡執行（本機 PowerShell／實驗室 Windows PowerShell／實驗室 WSL bash），不同位置的指令不放在同一個程式碼區塊。
    - **用工具核對，不靠目視：** 交出去之前，本機對整份指令清單跑 `python -m adlresearch.lab_lint <檔案> --sha <完整 sha> --milestone <M>`，有 FAIL 就修到沒有。實驗室的 preflight 指令帶上這次啟動的旗標：`--sha <完整 sha> --run <RUN> --expect new|resume --milestone <M> --budget-gpu-h <宣告值> --smoke`，數字與執行指令的預算旗標相同。兩者都不寫 manifest、不記時數。
    - **預算上限兩處一致：** `experiments/lab_caps.yaml` 只有使用者能改。使用者提高上限後，啟動或 `--resume` 指令裡的 `--budget-gpu-h` 要一起調整，交出去前核對兩處數字；只改一處會讓 run 一啟動就停，還被記一筆啟動時數。

## 程式與測試

16. 寫程式與測試時：
    - **預期值用程式算：** 測試裡的預期數值先用 Python 算出來再寫進測試，不手算；推導方式寫在註解或 docstring。
    - **bug 修正附回歸測試：** 每個 bug 修正（包括其他 session 回報的）都附一個修正前會失敗的測試。
    - **spec 數字寫成 assert：** spec 或 ticket 寫明的數字（步數、分層數量、門檻、LoRA target modules 數量等）在 dry-run 或測試裡寫成 assert。實際結果不符時先停下來說明差異、判斷哪一邊錯，交給使用者決定；不能改測試去配合結果，也不能只在收尾時附帶一句。
    - **測試範圍依改動大小：**
      - 局部改動（文件、註解、單一模組內的小修正，不動其他模組會呼叫的介面）：只跑受影響的測試檔，例如 `pytest training/tests/test_memory.py`。
      - commit 之前、ticket 收尾、或改到共用介面／跨模組行為：跑完整 pytest 並通過。
      - 不確定屬於哪一種，就跑完整 pytest。
      - 不論哪一種，都要等測試跑完、看到結果才能收尾。

## 協作

17. 跟使用者協作時：
    - **平行 agent 先問：** 同時開超過 2 個 sub-agent 或 review agent（尤其是大型分支的 code review）之前，先估計範圍（檔案數、行數）並徵求使用者同意。
    - **請使用者動手前先說明：** 請使用者執行某個步驟（例如填 checklist、標 gold 標籤）之前，先用一兩句話說明那是什麼、為什麼要做、要用哪個檔案或指令。
