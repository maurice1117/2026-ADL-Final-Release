---
type: idea
node_id: idea:seller-planner-distillation
title: "Planner-distilled seller LoRA (R097-R100, conditional)"
stage: proposed
outcome: pending
added: 2026-12-20T16:05:57Z
based_on: []
target_gaps: []
tags: ["seller", "distillation", "dagger", "next-phase"]
---

# Planner-distilled seller LoRA (R097-R100, conditional)

**stage:** `proposed`  ·  **outcome:** `pending`

SFT a seller LoRA on a scripted planner's decisions (CPU sim trajectories + planner relabels of R096 contexts)

## Thesis
If the base model cannot execute the pricing persona reliably, distil the planner into the LoRA with persona-conditioned price levels; offline gate R099 reuses Seller V1 metrics before the R100 market.

## Key risks
Sim-to-real context gap; LoRA may override the persona price level and remove the best-of-3 hedge; about 9-10 GPU-h.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

