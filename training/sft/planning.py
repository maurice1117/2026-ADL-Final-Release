"""Deterministic step planning: token-budget batches of per-turn samples.

A sample is a (record_index, turn, n_tokens) reference.  Samples are shuffled with the seed and
packed *in order* into optimizer steps of at least `batch_tokens` tokens (the last step may be
smaller).  Inside a step every sample is its own forward pass, so samples never attend to each
other; gradients are accumulated and normalised by the step's target-token count.
"""
from __future__ import annotations

import random


def sample_refs(records, max_len: int | None = None):
    refs = []
    for ri, rec in enumerate(records):
        for s in rec["samples"]:
            if max_len is None or s["n_tokens"] <= max_len:
                refs.append((ri, s["turn"], s["n_tokens"]))
    return refs


def plan_steps(refs, batch_tokens: int, seed: int, epochs: int = 1):
    """list of steps; each step is a list of refs.  Same inputs -> same plan (resume relies on it)."""
    steps = []
    for e in range(epochs):
        order = list(refs)
        random.Random(seed * 1000003 + e).shuffle(order)
        cur, tot = [], 0
        for ref in order:
            cur.append(ref)
            tot += ref[2]
            if tot >= batch_tokens:
                steps.append(cur)
                cur, tot = [], 0
        if cur:
            steps.append(cur)
    return steps


def select_records(records, max_records: int | None):
    """Smoke: the first N records by id (deterministic)."""
    recs = sorted(records, key=lambda r: r["id"])
    return recs[:max_records] if max_records else recs


def warmup_steps(total_steps: int, ratio: float) -> int:
    return max(1, round(total_steps * ratio)) if ratio > 0 else 0
