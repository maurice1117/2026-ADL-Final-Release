# Research Wiki Query Pack

_Auto-generated. Do not edit._

## Open Gaps
# Gap Map

_Field gaps with stable IDs._

- **G1 Buyer state tracking in multi-unit markets** (unresolved, added 2026-12-09). Base Qwen3.5-4B buyers keep buying units that are already worth nothing, even though `units_bought` and `utility_of_next_unit` are in every observation (exp:r011). Literature to date says buyers are harder (paper:xia2024_measuring_bargaining_abilities) but does not isolate state tracking. Ideas: idea:strategy-persona-v1.
- **G2 Measuring small effects with anchor-based grades** (unresolved, added 2026-12-09). With 3 TA anchors, the anchor gap was only $2-15 for buyers, so grade units inflate; anchors shift with opponents (exp:r010 vs exp:r011). Round 1 switched the decision metric to raw $ differences (|d| >= $20, CI excluding 0). How many economies are needed is still open.
- **G3 Official-trajectory SFT under distribution shift** (unresolved, added 2026-12-09). Whether SFT on the official data helps or hurts current-engine behaviour, especially buyers; full data is infeasible on the compute budget (exp:r012). Ideas: idea:official-sft-r16.

## Key Papers (8 total)
- [paper:bansal2025_magentic_marketplace_opensource] Magentic Marketplace: An Open-Source Environment for Studying Agentic Markets: Open-source two-sided agentic market sim; frontier agents show first-proposal bias and manipulation vulnerability
- [paper:chen2023_fireact_toward_language] FireAct: Toward Language Agent Fine-tuning: Fine-tuning small LMs on diverse teacher agent trajectories gives large agent gains
- [paper:chen2024_agentflan_designing_data] Agent-FLAN: Designing Data and Methods of Effective Agent Tuning for Large Language Models: Decouple format-following from reasoning in agent SFT data; add negative samples against hallucination
- [paper:fu2023_improving_language_model] Improving Language Model Negotiation with Self-Play and In-Context Learning from AI Feedback: Self-play + AI-feedback in-context learning improves negotiation price; only strong models benefit
- [paper:laskar2026_sft_toolcalling_agents] SFT or RL for Tool-Calling Agents? A Controlled Study Across Data, Method, and Scale: LoRA SFT is strongest in-distribution for small tool-calling agents; GRPO adds little over it
- [paper:liu2026_from_chats_markets] From Chats to Markets: AgenticPay for LLM-Powered Negotiation in Multi-Agent Commerce: Multi-agent commerce benchmark; open-weight models degrade more as markets go multi-sided
- [paper:singh2023_beyond_human_data] Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models: Rejection-sampling self-training with binary reward (ReST-EM); few iterations before overfitting
- [paper:xia2024_measuring_bargaining_abilities] Measuring Bargaining Abilities of LLMs: A Benchmark and A Buyer-Enhancement Method: Buyer is harder than seller for LLMs; deterministic offer generator + LLM narrator lifts buyer deal rate
## Recent Relationships (14 total)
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
