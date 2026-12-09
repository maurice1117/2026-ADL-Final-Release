---
type: idea
node_id: idea:strategy-persona-v1
title: "Strategy persona v1 (B1/B3)"
stage: active
outcome: pending
added: 2026-12-09T03:31:21Z
based_on: ["paper:xia2024_measuring_bargaining_abilities", "paper:bansal2025_magentic_marketplace_opensource"]
target_gaps: ["gap:G1"]
tags: ["persona", "buyer", "state-tracking", "round1"]
---

# Strategy persona v1 (B1/B3)

**stage:** `active`  ·  **outcome:** `pending`

Rule-based strategy persona at inference time, buyer state-tracking rules first

## Thesis
Hypothesis (EXPERIMENT_PLAN H1, RQ1): B1 > B0 mainly by fewer strategy/state errors, not format. M1a evidence that motivates it: B0 buyer F4 (duplicate / excess purchases) 3/3, overpay 0/3, and the needed state (units_bought, utility_of_next_unit) is in every observation. Test: B1 - B0 raw $ difference per market, |d| >= $20 and 95% CI excluding 0 (rule revised 2026-12-09).

## Key risks
Persona written from a single E1 pilot (overfitting E1); same-market interference between variants; buyer raw SD about $114 per agent-market means many blocks are needed.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

