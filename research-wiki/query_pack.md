# Research Wiki Query Pack

_Auto-generated. Do not edit._

## Open Gaps
# Gap Map

_Field gaps with stable IDs._

- **G1 Buyer state tracking in multi-unit markets** (unresolved, added 2026-12-09). Base Qwen3.5-4B buyers keep buying units that are already worth nothing, even though `units_bought` and `utility_of_next_unit` are in every observation (exp:r011). Literature to date says buyers are harder (paper:xia2024_measuring_bargaining_abilities) but does not isolate state tracking. Ideas: idea:strategy-persona-v1.
- **G2 Measuring small effects with anchor-based grades** (unresolved, added 2026-12-09). With 3 TA anchors, the anchor gap was only $2-15 for buyers, so grade units inflate; anchors shift with opponents (exp:r010 vs exp:r011). Round 1 switched the decision metric to raw $ differences (|d| >= $20, CI excluding 0). How many economies are needed is still open.
- **G3 Official-trajectory SFT under distribution shift** (unresolved, added 2026-12-09). Whether SFT on the official data helps or hurts current-engine behaviour, especially buyers; full data is infeasible on the compute budget (exp:r012). Ideas: idea:official-sft-r16.

## Key Papers (14 total)
- [paper:al2025_cot_not_cot] To CoT or not to CoT? Chain-of-thought helps mainly on math and symbolic reasoning: Chain-of-thought gains concentrate on math and symbolic tasks; small elsewhere. [abstract-level only, not read in full; NEXT_PHASE brief sec. C]
- [paper:bansal2025_magentic_marketplace_opensource] Magentic Marketplace: An Open-Source Environment for Studying Agentic Markets: Open-source two-sided agentic market sim; frontier agents show first-proposal bias and manipulation vulnerability
- [paper:bergemann2026_training_language_models] Training Language Models for Bilateral Trade with Private Information: Quick-conceding strategies get the lowest surplus; SFT doubles surplus share but lowers deal rate, GRPO after SFT restores deal rate and erodes surplu
- [paper:chen2023_fireact_toward_language] FireAct: Toward Language Agent Fine-tuning: Fine-tuning small LMs on diverse teacher agent trajectories gives large agent gains
- [paper:chen2024_agentflan_designing_data] Agent-FLAN: Designing Data and Methods of Effective Agent Tuning for Large Language Models: Decouple format-following from reasoning in agent SFT data; add negative samples against hallucination
- [paper:choudhury2025_better_than_your] Better than Your Teacher: LLM Agents that learn from Privileged AI Feedback: DAgger-style iterative SFT with a privileged teacher correcting states the student visits; teacher advice must stay realizable from the student's obse
- [paper:fish2024_algorithmic_collusion_large] Algorithmic Collusion by Large Language Models: LLM pricing agents reach supracompetitive prices quickly; small prompt wording changes shift the price level. [abstract-level only, not read in full; 
- [paper:fu2023_improving_language_model] Improving Language Model Negotiation with Self-Play and In
## Recent Relationships (15 total)
  paper:laskar2026_sft_toolcalling_agents --extends--> paper:chen2023_fireact_toward_language
  paper:bansal2025_magentic_marketplace_opensource --addresses_gap--> paper:liu2026_from_chats_markets
  paper:chen2024_agentflan_designing_data --extends--> paper:chen2023_fireact_toward_language
  idea:strategy-persona-v1 --inspired_by--> paper:xia2024_measuring_bargaining_abilities
  idea:strategy-persona-v1 --inspired_by--> paper:bansal2025_magentic_marketplace_opensource
  idea:strategy-persona-v1 --addresses_gap--> gap:G1
  idea:official-sft-r16 --inspired_by--> paper:laskar2026_sft_toolcalling_agents
  idea:official-sft-r16 --inspired_by--> paper:chen2024_agentflan_designing_data
  idea:official-sft-r16 --inspired_by--> paper:chen2023_fireact_toward_language
  idea:official-sft-r16 --addresses_gap--> gap:G3
  idea:official-sft-r16 --tested_by--> exp:r012
  exp:r011 --supports--> idea:stra
