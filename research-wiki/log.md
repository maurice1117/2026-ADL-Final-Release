# Research Wiki Log

_Append-only timeline._
- `2026-12-04T12:39:09Z` Wiki initialized
- `2026-12-07T04:10:24Z` ingest_paper: ingested paper:fu2023_improving_language_model (arxiv:)
- `2026-12-07T04:10:24Z` ingest_paper: ingested paper:bansal2025_magentic_marketplace_opensource (arxiv:)
- `2026-12-07T04:10:24Z` ingest_paper: ingested paper:xia2024_measuring_bargaining_abilities (arxiv:)
- `2026-12-07T04:10:24Z` ingest_paper: ingested paper:liu2026_from_chats_markets (arxiv:)
- `2026-12-07T04:10:24Z` ingest_paper: ingested paper:singh2023_beyond_human_data (arxiv:)
- `2026-12-07T04:10:24Z` ingest_paper: ingested paper:chen2024_agentflan_designing_data (arxiv:)
- `2026-12-07T04:10:24Z` ingest_paper: ingested paper:chen2023_fireact_toward_language (arxiv:)
- `2026-12-07T04:10:25Z` ingest_paper: ingested paper:laskar2026_sft_toolcalling_agents (arxiv:)
- `2026-12-09T03:31:21Z` upsert_idea: added idea:strategy-persona-v1 [stage=active outcome=pending]
- `2026-12-09T03:31:21Z` upsert_idea: added idea:official-sft-r16 [stage=piloted outcome=pending]
- `2026-12-09T03:31:21Z` add_experiment: added exp:r010 [verdict=partial confidence=low]
- `2026-12-09T03:31:22Z` add_experiment: added exp:r011 [verdict=partial confidence=low]
- `2026-12-09T03:31:22Z` add_experiment: added exp:r012 [verdict=yes confidence=high]
- `2026-12-09T03:31:34Z` round1 update: gaps G1-G3, ideas strategy-persona-v1/official-sft-r16, experiments r010-r012 (sources: refine-logs/BASELINE_REPORT.md, FAILURE_ANALYSIS.md, EXPERIMENT_TRACKER.md); no claims created (claims are born only via proof-checker)
- `2026-12-10T17:39:11Z` add_experiment: added exp:r044 [verdict=no confidence=medium]
- `2026-12-10T17:39:11Z` add_experiment: added exp:r044b [verdict=partial confidence=low]
- `2026-12-10T17:39:12Z` plan: R045 (= R042-E) exploratory matched-market validation added as EXPERIMENT_PLAN Round 2 §13 (pending user approval); B0/P-AB/P-AB' each in 3 matched E1 configurations (seed 0, e0-e2), own history; not R042, §11.4 unchanged; tooling adlresearch/explore.py; no GPU run yet. Wiki backfill: exp:r044 (verdict no), exp:r044b (partial, exploratory).
- `2026-12-10T17:44:52Z` approved: R045 (= R042-E, plan Round 2 §13) approved by the user; lab cap M4-explore 8.5 GPU-h; §13.6 pattern definitions frozen before any R045 result; no GPU run yet.
- `2026-12-11T01:41:43Z` amended: R045 now starts with a go/no-go (plan §13.7a, D11, user decision before any R045 market result was examined): R045b (P-AB) e0 only vs R011 B0 e0; GO = no_call <= 20% and (M_dup down >= $20 or M_miss down >= 0.15) (thresholds from §4.2/§4.5, unchanged); NO-GO stops R045 incl. P-AB'. Tooling: materialize --stop-after-markets, explore gate. R045a (already started at 5f380c0) to be paused and resumed only on GO.
- `2026-12-11T03:05:44Z` R045 go/no-go (§13.7a): GO. R045b P-AB e0 vs R011 B0 e0 (commit ff2379a, 0.90 GPU-h): all engineering checks pass (infra 0/90, no_call 0.022); M_dup $26.3 vs $109.6, M_miss 0.058 vs 0.396, D 0.212 vs 0.478, qty>1 0 vs 20, R $5.08 vs $17.54; surplus $127.2 vs -$30.3 descriptive only (1 market, 3 agents). Screening result, not a finding. M4-explore spent so far 2.74 of 8.5 GPU-h.
- `2026-12-11T03:07:18Z` decision: after GO, run R045b e1-e2 then R045a e1-e2 (P-AB vs B0, 3 configs, ~6.2 GPU-h cumulative); R045c (P-AB') deferred until those 6 markets are seen (needs the user to raise M4-explore to ~9.5 h). §13.6 patterns unchanged.
- `2026-12-11T08:33:56Z` add_experiment: added exp:r045 [verdict=partial confidence=low]
- `2026-12-11T14:39:13Z` R045 CPU failure analysis (plan §13.12.1): (A) P-AB's -$51 in e1 is mostly one B0 seat's unusually good market (B0 r3 $281.9); P-AB r3 had 17/29 no_stock failures with retries, 2x output tokens (6 round_budget forced waits in e1), and stale-utility repeat buys (69% of its not-in-utility buys restate an old utility from own history). (B) B0 bulk buying is all-or-nothing, decided at tick 2 (qty 3 of P06): 3/12 B0 agent-markets, surplus -146.6/-31.5/-25.9; excluding them: R045a B0 7 of 9 agent-markets mean $122.6 (all 9: $89.0), pooled R011+R045a 9 of 12 mean $101.5 (all 12: $59.2), vs P-AB 9 mean $131.2; exclusion is one-sided and outcome-linked, descriptive only (corrected 2026-12-11). (C) R/M_miss score failed no_stock buys as zero regret, overstating P-AB. Hypotheses only.
- `2026-12-12` R046 lab precheck INVALID twice (engineering, not results): (1) token counter used BatchEncoding key count; (2) prompt replay put the persisting private_state into every past tool call, while the engine adds it only when the model wrote it in that call (14/185 contexts, one agent). Fixed with diag.written_state / load_contexts(state_args="engine"). FACT: R044/R044b replayed 3 of 100 sampled turns (TA-source history) with this extra state; verdicts unchanged (plan §14.8).
- `2026-12-12` R046 done (2,460 gens, infra 0, 2.746 GPU-h; plan §14.11). No rule is a market candidate (branch none; resource decision, not a verdict). FACT: q1 cut qty>1 at tick 2 (-0.404 [-0.537,-0.275]) but not in bulk-repeat contexts (+0.028 [-0.011,0.067]); P-ignore and P-terse did not change D (CIs include 0) and terse barely shortened output (528->508 tokens); S1 (mechanism only) lowered D -0.086 [-0.147,-0.027] but also V -0.072 [-0.114,-0.030] and output to 97 tokens. HYPOTHESIS (untested): behaviour already in the history overrides persona instructions (conversational inertia).
