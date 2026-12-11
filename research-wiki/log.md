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
