# 08: Buyer 缺口診斷（R095 的軌跡，CPU）

**Status:** resolved
**Type:** research
**Blocked by:** None
**依據：** `refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_02.md` §4

回答 §4.2 的四個問題；產出診斷文件與進版控的腳本。事前登記的判讀：可回收金額上界低於約 $25 → buyer 維持 R093。

## Comments

## Answer

`refine-logs/NEXT_PHASE_BUYER_GAP_01.md`；腳本 `adlresearch/buyergap.py`、測試 `tests/test_buyergap.py`。結論：可回收上界約 $15（靜態重播，誤差約 $20），低於事前登記的 $25 → buyer 維持 R093。30 個回合平均 17.2 次成功購買、8.5 次搶購落空、3.0 次開場空看板；沒買到的商品全部曾經可買，是回合數與搶購的結構性限制。
