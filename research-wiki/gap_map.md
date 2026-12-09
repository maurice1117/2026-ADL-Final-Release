# Gap Map

_Field gaps with stable IDs._

- **G1 Buyer state tracking in multi-unit markets** (unresolved, added 2026-12-09). Base Qwen3.5-4B buyers keep buying units that are already worth nothing, even though `units_bought` and `utility_of_next_unit` are in every observation (exp:r011). Literature to date says buyers are harder (paper:xia2024_measuring_bargaining_abilities) but does not isolate state tracking. Ideas: idea:strategy-persona-v1.
- **G2 Measuring small effects with anchor-based grades** (unresolved, added 2026-12-09). With 3 TA anchors, the anchor gap was only $2-15 for buyers, so grade units inflate; anchors shift with opponents (exp:r010 vs exp:r011). Round 1 switched the decision metric to raw $ differences (|d| >= $20, CI excluding 0). How many economies are needed is still open.
- **G3 Official-trajectory SFT under distribution shift** (unresolved, added 2026-12-09). Whether SFT on the official data helps or hurts current-engine behaviour, especially buyers; full data is infeasible on the compute budget (exp:r012). Ideas: idea:official-sft-r16.
