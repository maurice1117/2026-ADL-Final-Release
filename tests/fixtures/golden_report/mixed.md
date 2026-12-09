# Run 回報

產生時間：2026-12-09T12:00:00+00:00

## 總覽

| Run | 狀態 | 角色 | GPU-h | 每市場分鐘 | 市場時間 gate | B0 no_call gate |
|---|---|---|---|---|---|---|
| R020 | pending | 無資料 | 0.00 | 無資料 | 無資料 | 無資料 |
| R021 | running | seller | 0.50 | 無資料 | 無資料 | 無資料 |
| R022 | completed | seller | 1.75 | 無資料 | 無資料 | 無資料 |
| R023 | failed | seller | 0.10 | 無資料 | 無資料 | 無資料 |
| R024 | completed | seller | 0.30 | 無資料 | 無資料 | 無資料 |

## R020

- 狀態：**pending**；config in experiments/, no manifest yet
- 類型：市場評估；里程碑 無資料；manifest：無資料
- GPU-h：0.00；wall time：0.0 s；最後 heartbeat：無資料
- 市場數：無資料；每市場 無資料 分鐘（無資料）

**Sessions**

無資料

**失敗分布（analyzer）**

無資料

**判定結果（主判定＝raw 美元差，metrics）**

無資料

**機制指標（B1−B0 成對；次要證據，不參與主判定）**

無資料

## R021

- 狀態：**running**；heartbeat 30s old <= 180s
- 類型：市場評估；里程碑 M1a；manifest：R021
- GPU-h：0.50；wall time：1800.0 s；最後 heartbeat：2026-12-09T11:59:30+00:00
- 市場數：無資料；每市場 無資料 分鐘（無資料）

**Sessions**

| # | 狀態 | 開始 | wall (s) | GPU-h | exit |
|---|---|---|---|---|---|
| 1 | running | 2026-12-09T11:30:00+00:00 | 1800.0 | 0.50 | - |

**失敗分布（analyzer）**

無資料

**判定結果（主判定＝raw 美元差，metrics）**

無資料

**機制指標（B1−B0 成對；次要證據，不參與主判定）**

無資料

## R022

- 狀態：**completed**；manifest status completed
- 類型：市場評估；里程碑 M1a；manifest：R022
- GPU-h：1.75；wall time：6300.0 s；最後 heartbeat：2026-12-09T12:00:00+00:00
- 市場數：無資料；每市場 無資料 分鐘（無資料）

**Sessions**

| # | 狀態 | 開始 | wall (s) | GPU-h | exit |
|---|---|---|---|---|---|
| 1 | lost | 2026-12-08T09:00:00+00:00 | 3600.0 | 1.00 | - |
| 2 | completed | 2026-12-08T11:00:00+00:00 | 2700.0 | 0.75 | 0 |

**失敗分布（analyzer）**

無資料

**判定結果（主判定＝raw 美元差，metrics）**

無資料

**機制指標（B1−B0 成對；次要證據，不參與主判定）**

無資料

## R023

- 狀態：**failed**；manifest status failed
- 類型：市場評估；里程碑 M1a；manifest：R023
- GPU-h：0.10；wall time：360.0 s；最後 heartbeat：2026-12-09T12:00:00+00:00
- 市場數：無資料；每市場 無資料 分鐘（無資料）

**Sessions**

| # | 狀態 | 開始 | wall (s) | GPU-h | exit |
|---|---|---|---|---|---|
| 1 | failed | 2026-12-08T09:00:00+00:00 | 360.0 | 0.10 | 1 |

**失敗分布（analyzer）**

無資料

**判定結果（主判定＝raw 美元差，metrics）**

無資料

**機制指標（B1−B0 成對；次要證據，不參與主判定）**

無資料

## R024

- 狀態：**completed**；manifest status completed
- 類型：SFT；里程碑 M1a；manifest：R024_sft_seller_smoke
- GPU-h：0.30；wall time：1080.0 s；最後 heartbeat：2026-12-09T12:00:00+00:00

**Sessions**

無資料

**SFT**

- mode smoke；steps 30；val_loss 1.2500；vLLM check {"parse_rate": 1.0, "passed": true}

**失敗分布（analyzer）**

無資料

**判定結果（主判定＝raw 美元差，metrics）**

無資料

**機制指標（B1−B0 成對；次要證據，不參與主判定）**

無資料

## 帳本

- 已用 2.65 GPU-h / 上限 25；剩餘 **22.35** GPU-h；預算 gate：PASS（Colab 帳；不含 3090）

**實驗室 3090 帳（各里程碑上限，不計入 25 GPU-h）**

無資料
