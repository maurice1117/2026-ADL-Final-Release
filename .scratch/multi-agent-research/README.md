# Multi-agent research (Task B) — scripts and outputs

CPU only. No GPU, no generation, no new market. Never reads R045b or `runs/R045_analysis/` (scripts refuse those
paths). Report: `refine-logs/MULTI_AGENT_RESEARCH_BRIEF_01.md`.

Run from the repo root with the interpreter that has `pyyaml` / `pydantic` (here: `py`):

| script | what | output |
|---|---|---|
| `casting_sim.py` | official casting code (`adlmarket.casting.plan_markets`, unmodified) with dummy agents: do one student's 3 persona copies ever share a market? phases 2 and 3, class sizes 5–150, 50 seeds x 3 economies | `out/casting_sim.json`, `out/casting_sim.md` |
| `collisions.py` | replay of 8 existing markets (R085a/b on E4; R011, R045a e0–e2 on E1; R010 e0_m0/m1 TA-only buyers) in true execution order; pairwise overlap / collision metrics; per-capita competitor composition; demand vs stock; no_stock attribution (6 categories + pivotal analysis); economics of each no_stock; end-of-market state | `out/collisions.md`, `out/pairs.json`, `out/no_stock_events.json`, `out/demand_gap.json`, `out/end_state.json` |
| `congestion.py` | success rate by (own oracle best?, visible stock); cost of diversifying (best − 2nd-best other listing); crude unilateral inventory-aware re-ranking with cross-economy success rates | `out/congestion.md` |
| `persona_agreement.py` | R084 generations: does the persona change L1's action more than resampling does? | `out/persona_agreement.md`, `.json` |

Replay check: 2254/2254 purchase attempts agree with the reconstructed stock (ok ⇔ stock ≥ qty).
