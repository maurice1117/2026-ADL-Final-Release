---
type: idea
node_id: idea:official-sft-r16
title: "Official-data per-turn SFT, LoRA r16 (B2/B3)"
stage: piloted
outcome: pending
added: 2026-12-09T03:31:21Z
based_on: ["paper:laskar2026_sft_toolcalling_agents", "paper:chen2024_agentflan_designing_data", "paper:chen2023_fireact_toward_language"]
target_gaps: ["gap:G3"]
tags: ["sft", "lora", "official-data", "round1"]
---

# Official-data per-turn SFT, LoRA r16 (B2/B3)

**stage:** `piloted`  ·  **outcome:** `pending`

SFT on the official trajectories, one assistant turn per sample, r16 LoRA on attention + MLP

## Thesis
Hypothesis (H2, RQ2): format validity >= B0; buyer strategy may get worse because the official data differs from the current engine (multi-unit diminishing values). Pipeline verified by R012 (trains, loads in vLLM, changes outputs, parses 8/8); market effect not measured yet.

## Key risks
Full data is infeasible at the measured ~1,600 tok/s on an RTX 3090 (seller ~23 h, buyer ~52 h), so M3 must subsample. LoRA does not cover the 24 linear-attention projection layers.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

