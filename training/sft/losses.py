"""Chunked cross-entropy on the target positions only (torch imported lazily).

With vocab ~248k, full-sequence fp32 logits for a 16k-token sample are ~16 GB (plan §6.2).  We
never build them: the backbone returns hidden states, only positions whose label is a target
token are kept, and lm_head + CE run `chunk` positions at a time under activation
checkpointing, so at most chunk x vocab logits exist and none are stored for backward.
"""
from __future__ import annotations


def chunked_ce_sum(hidden, weight, labels, chunk: int = 1024, ignore_index: int = -100):
    """Sum of token cross-entropies.

    hidden [L, H] (already the states that *predict* labels[i]), weight [V, H] (lm_head),
    labels [L].  Returns (loss_sum fp32 scalar, n_target_tokens)."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    keep = labels != ignore_index
    h, y = hidden[keep], labels[keep]
    n = int(y.numel())

    def piece(hc, yc, w):
        return F.cross_entropy((hc @ w.t()).float(), yc, reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, n, chunk):
        hc, yc = h[i:i + chunk], y[i:i + chunk]
        if hc.requires_grad or weight.requires_grad:
            total = total + checkpoint(piece, hc, yc, weight, use_reentrant=False)
        else:
            total = total + piece(hc, yc, weight)
    return total, n


def shift_for_loss(hidden, labels):
    """Hidden state i predicts token i+1: drop the last state and the first label."""
    return hidden[:-1], labels[1:]
