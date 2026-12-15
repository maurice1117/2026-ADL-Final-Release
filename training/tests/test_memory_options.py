"""E0 (L1 memory engineering, 2026-12-13): numerical-equivalence and lifecycle tests for the three
memory switches in sft/memory.py, on CPU.  CPU results are NOT sufficient evidence for GPU numerics
(bf16 kernels, fla, CUDA RNG); E1 checks those on the 3090.

Model: the real Qwen3.5-4B text config (D:/cache/... HF cache) shrunk to 4 decoder layers
(3 linear-attention + 1 full-attention, same order as the real model) and small widths, random
weights, float32, gradient checkpointing ON (non-reentrant, as train.py), LoRA on the fixed L1
regex (r=16, alpha=32).  Training step mirrors train.py: backbone forward, shift, chunked CE on the
target positions, backward of sum/n_target, clip_grad_norm(1.0), AdamW(lr 1e-4), cosine-free.

Tolerances -- fixed BEFORE the first run of this file (AGENTS #16; not to be loosened afterwards):
  * offload_activations, mem_cap_gib: EXACT (torch.equal on every compared tensor).  They only move
    storage / cap the allocator; any difference is a bug.
  * mlp_tile, lora_dropout = 0, vs the untiled baseline (float32):
      TILE_RTOL = 1e-5  relative L2 error for forward hidden states, losses, LoRA gradients and AdamW
                        moments.  Rationale: only the GEMM row-blocking changes; fp32 rounding of a
                        different blocking is ~1e-7 relative, 1e-5 leaves two orders of margin.
      UPDATE_RTOL = 1e-4 relative L2 error of the parameter UPDATE (theta_k - theta_0) after k steps.
                        AdamW divides by sqrt(v), which amplifies tiny gradient differences in
                        near-zero coordinates, so the update gets one more order.
  * mlp_tile, lora_dropout = 0.05: compared with a reference that runs the SAME tiles with plain
    autograd (no recomputation), so both draw the dropout masks in the same order; same TILE_RTOL /
    UPDATE_RTOL.  This checks that backward reproduces the forward dropout masks.  (Against the
    untiled run the masks differ by construction, so no equality is expected there.)
  * frozen (non-LoRA) parameters: EXACT equality with their initial values in every run.
"""
import copy
import glob
import json
import sys
import weakref
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sft import config as C  # noqa: E402

TILE_RTOL = 1e-5
UPDATE_RTOL = 1e-4

CFG_JSON = next(iter(glob.glob("D:/cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/config.json")
                     + glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/config.json"))), None)
needs_arch = pytest.mark.skipif(CFG_JSON is None, reason="Qwen3.5-4B config.json not in local HF cache")

L1_JSON = ROOT / "configs" / "sft_l1.json"
SEQ = 100          # tokens per sample: 4 tiles of 32 with a short last tile
TILE = 32
N_STEPS = 3


# ------------------------------------------------------------------ config (no torch) ---

def test_baseline_config_hash_unchanged():
    # expected hashes: computed with the pre-E0 sft/config.py (git HEAD 9b99e1f) via
    # config_hash(load_config(...)) / config_hash(make_run_spec(cfg, "buyer", "full"))
    l1 = C.load_config(L1_JSON)
    assert C.config_hash(l1) == "0023fedb9b30d419f464190be4cee560a5ed3aa17768b1a7b0c7175dc78daa6e"
    assert C.config_hash(C.make_run_spec(l1, "buyer", "full")) == \
        "4eb0d1154b4900548105fc97a9266f6684e86b51329cfd4fc68529e2db957ed6"
    assert C.config_hash(C.load_config()) == "8aaa2041b17a9e3a5dbe3b93d86af89fa79a797ce7514670453412c616131cb6"
    assert not set(C.MEMORY_DEFAULTS) & set(l1.to_dict())
    # all switches off by default
    assert (l1.offload_activations, l1.offload_pin, l1.mlp_tile, l1.mem_cap_gib) == (False, "auto", 0, 0.0)


def test_switches_enter_the_hash_only_when_on():
    base = C.load_config(L1_JSON).to_dict()
    for k, v in {"offload_activations": True, "offload_pin": "off", "mlp_tile": 4096, "mem_cap_gib": 22.0}.items():
        cfg = C.config_from_dict({**base, k: v})
        assert cfg.to_dict()[k] == v and C.config_hash(cfg) != C.config_hash(C.config_from_dict(base))


@pytest.mark.parametrize("bad,msg", [
    ({"offload_activations": True, "gradient_checkpointing": False}, "needs gradient_checkpointing"),
    ({"offload_pin": "yes"}, "offload_pin"),
    ({"mlp_tile": -1}, "mlp_tile"),
    ({"mlp_tile": True}, "mlp_tile"),
    ({"mem_cap_gib": -1}, "mem_cap_gib"),
])
def test_bad_switch_values_rejected(bad, msg):
    with pytest.raises(C.ConfigRejected, match=msg):
        C.config_from_dict({**C.load_config(L1_JSON).to_dict(), **bad})


# ------------------------------------------------------------------ mem cap (fake torch) ---

def test_cap_fraction_and_apply():
    from sft.memory import GIB, apply_mem_cap, cap_fraction
    total = 24 * GIB                            # a 24 GiB card
    assert cap_fraction(22.0, total) == 22.0 / 24.0      # 0.9166...
    assert cap_fraction(30.0, total) == 1.0               # clamped
    with pytest.raises(ValueError):
        cap_fraction(0, total)

    calls = []

    class _Props:
        total_memory = total

    class _Cuda:
        @staticmethod
        def get_device_properties(d):
            return _Props()

        @staticmethod
        def set_per_process_memory_fraction(f, d):
            calls.append((f, d))

    class _Torch:
        cuda = _Cuda()

    assert apply_mem_cap(0.0, _Torch()) == {} and calls == []           # off: torch untouched
    info = apply_mem_cap(22.0, _Torch())
    assert calls == [(22.0 / 24.0, 0)] and info["fraction"] == 22.0 / 24.0 and info["device_total_gib"] == 24.0


# ------------------------------------------------------------------ tiny real-architecture model ---

def _torch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    return torch


def _build(dropout, *, tile=0, ref_tiles=False):
    """Fresh model (seed 0) + LoRA, optionally with the tiled MLP or the plain-autograd tile reference."""
    torch = _torch()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM

    from sft.memory import apply_tiled_mlp

    tc = dict(json.load(open(CFG_JSON))["text_config"])
    tc.update(num_hidden_layers=4, layer_types=tc["layer_types"][:4], mtp_num_hidden_layers=0,
              vocab_size=512, eos_token_id=None, hidden_size=128, intermediate_size=320,
              num_attention_heads=4, num_key_value_heads=2, head_dim=32,
              linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
              linear_value_head_dim=16)
    cfg = AutoConfig.for_model(**tc)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=dropout,
                                          target_modules=C.L1_TARGET_REGEX, bias="none",
                                          task_type="CAUSAL_LM"))
    # LoRA B starts at zero; give it small values so gradients flow through every path from step 1
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
    inner = pm.get_base_model()
    layers = inner.model.layers
    if tile:
        assert apply_tiled_mlp(layers, tile) == len(layers)
    if ref_tiles:                     # same tiles, ordinary autograd (keeps every tile's graph)
        for layer in layers:
            orig = layer.mlp.forward
            layer.mlp.forward = (lambda x, _o=orig: torch.cat(
                [_o(x[:, i:i + TILE]) for i in range(0, x.shape[1], TILE)], dim=1))
    pm.train()
    return pm


def _batches(torch):
    g = torch.Generator().manual_seed(2)
    out = []
    for _ in range(N_STEPS):
        step = []
        for _ in range(2):            # two samples per optimizer step, backward one at a time
            ids = torch.randint(0, 512, (1, SEQ), generator=g)
            labels = torch.full((SEQ,), -100)
            labels[SEQ - 12:] = ids[0, SEQ - 12:]          # a short assistant target at the end
            step.append((ids, labels))
        out.append(step)
    return out


def _run(pm, *, offload=False, offload_kw=None):
    """N_STEPS AdamW steps as in train.py.  Returns everything the comparisons need."""
    torch = _torch()
    from sft.losses import chunked_ce_sum, shift_for_loss
    from sft.memory import activation_offload

    torch.manual_seed(123)            # dropout RNG stream, identical for every run
    inner = pm.get_base_model()
    backbone, head_w = inner.model, inner.get_output_embeddings().weight
    params = [p for p in pm.parameters() if p.requires_grad]
    names = [n for n, p in pm.named_parameters() if p.requires_grad]
    frozen0 = {n: p.detach().clone() for n, p in pm.named_parameters() if not p.requires_grad}
    theta0 = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    res = {"loss": [], "hidden": [], "grads": None, "names": names}
    for step in _batches(torch):
        n_tgt = sum(int((lab[1:] != -100).sum()) for _, lab in step)
        for ids, lab in step:
            ctx = activation_offload(**(offload_kw or {})) if offload else torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t)
            with ctx:
                hidden = backbone(input_ids=ids, use_cache=False).last_hidden_state[0]
            res["hidden"].append(hidden.detach().clone())
            h, y = shift_for_loss(hidden, lab)
            s, _ = chunked_ce_sum(h, head_w, y, 1024)
            (s / n_tgt).backward()
            res["loss"].append(float(s))
        if res["grads"] is None:
            res["grads"] = [p.grad.detach().clone() for p in params]
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    res["update"] = [p.detach() - t0 for p, t0 in zip(params, theta0)]
    res["adam"] = [(opt.state[p]["exp_avg"].clone(), opt.state[p]["exp_avg_sq"].clone()) for p in params]
    res["frozen_changed"] = [n for n, p in pm.named_parameters()
                             if not p.requires_grad and not torch.equal(p, frozen0[n])]
    res["rng"] = torch.get_rng_state()
    return res


def _rel(a, b):
    import torch
    num = sum(float(torch.sum((x - y).double() ** 2)) for x, y in zip(a, b)) ** 0.5
    den = sum(float(torch.sum(y.double() ** 2)) for y in b) ** 0.5
    return num / max(den, 1e-30)


def _assert_exact(a, b):
    import torch
    assert a["names"] == b["names"]
    assert a["loss"] == b["loss"]
    assert all(torch.equal(x, y) for x, y in zip(a["hidden"], b["hidden"]))
    assert all(torch.equal(x, y) for x, y in zip(a["grads"], b["grads"]))
    assert all(torch.equal(x, y) for x, y in zip(a["update"], b["update"]))
    assert all(torch.equal(m1, m2) and torch.equal(v1, v2) for (m1, v1), (m2, v2) in zip(a["adam"], b["adam"]))
    assert torch.equal(a["rng"], b["rng"])
    assert a["frozen_changed"] == [] and b["frozen_changed"] == []


def _assert_close(a, b):
    assert a["names"] == b["names"]
    assert _rel(a["hidden"], b["hidden"]) <= TILE_RTOL
    import torch
    assert _rel([torch.tensor(a["loss"])], [torch.tensor(b["loss"])]) <= TILE_RTOL
    assert _rel(a["grads"], b["grads"]) <= TILE_RTOL
    assert _rel([m for m, _ in a["adam"]], [m for m, _ in b["adam"]]) <= TILE_RTOL
    assert _rel([v for _, v in a["adam"]], [v for _, v in b["adam"]]) <= TILE_RTOL
    assert _rel(a["update"], b["update"]) <= UPDATE_RTOL
    assert a["frozen_changed"] == [] and b["frozen_changed"] == []


# ------------------------------------------------------------------ activation offload ---

@needs_arch
@pytest.mark.parametrize("dropout", [0.0, 0.05])
def test_offload_is_bit_identical(dropout):
    base = _run(_build(dropout))
    off = _run(_build(dropout), offload=True, offload_kw={"offload_cpu_tensors": True, "min_bytes": 0})
    _assert_exact(base, off)
    assert any(any(float(g.abs().sum()) > 0 for g in base["grads"]) for _ in [0])   # gradients are not trivial


@needs_arch
def test_offload_moves_only_layer_inputs_and_frees_them():
    """With checkpointing, the tensors autograd saves outside the checkpoint regions are each
    decoder layer's input hidden state (plus small ones).  With offload they leave the original
    storage: the original tensors are garbage-collected right after forward."""
    torch = _torch()
    import gc

    from sft.memory import OffloadStats, activation_offload

    def probe(offload):
        pm = _build(0.05)
        layers = pm.get_base_model().model.layers
        refs = []
        hooks = [lay.register_forward_pre_hook(lambda m, a: refs.append(weakref.ref(a[0]))) for lay in layers]
        st = OffloadStats()
        ids = torch.randint(0, 512, (1, SEQ), generator=torch.Generator().manual_seed(3))
        ctx = (activation_offload(stats=st, offload_cpu_tensors=True, min_bytes=4096) if offload
               else torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t))
        with ctx:
            out = pm.get_base_model().model(input_ids=ids, use_cache=False).last_hidden_state
        for h in hooks:
            h.remove()
        gc.collect()
        alive = [i for i, r in enumerate(refs[:len(layers)]) if r() is not None]
        out.sum().backward()             # backward still works after the originals are gone
        return alive, st, len(layers)

    alive_base, _, n = probe(False)
    alive_off, st, _ = probe(True)
    assert alive_base == list(range(n))   # baseline: every layer input stays alive until backward
    # offload: only layer 0's input survives.  It is the embedding output, which
    # enable_input_require_grads turns into a grad-requiring LEAF; autograd's AccumulateGrad node
    # holds leaves directly, not through saved-tensor hooks (found 2026-12-13 in this test's first
    # run; one boundary = SEQ x hidden x 2 B, about 0.13 GiB at 27.5k tokens on the real model)
    assert alive_off == [0]
    # what was moved: the n layer inputs [1, SEQ, hidden] (+ a few final-norm tensors); 4 KiB threshold
    assert n <= st.packed <= n + 4 and st.pinned_bytes == 0 and st.pin_fallbacks == 0


@needs_arch
def test_offload_pinned_failure_falls_back_to_pageable(monkeypatch):
    torch = _torch()
    from sft.memory import OffloadStats, activation_offload

    real_empty = torch.empty
    attempts = []

    def fake_empty(*a, **k):
        if k.get("pin_memory"):
            attempts.append(1)
            raise RuntimeError("CUDA error: out of memory (pinned host allocation)")
        return real_empty(*a, **k)

    import sft.memory as M
    monkeypatch.setattr(M, "_pin_possible", lambda: True)
    monkeypatch.setattr(torch, "empty", fake_empty)
    st = OffloadStats()
    base = _run(_build(0.0))
    off = _run(_build(0.0), offload=True, offload_kw={"offload_cpu_tensors": True, "min_bytes": 0,
                                                      "pin": "auto", "stats": st})
    _assert_exact(base, off)
    # auto: the first pinned allocation fails once, then pageable for every later tensor
    assert st.pin_fallbacks == len(attempts) == 1 and st.pinned_bytes == 0 and st.pageable_bytes > 0
    with pytest.raises(RuntimeError, match="pinned"):
        _run(_build(0.0), offload=True, offload_kw={"offload_cpu_tensors": True, "min_bytes": 0, "pin": "on"})


# ------------------------------------------------------------------ sequence-tiled MLP ---

@needs_arch
def test_tiled_mlp_matches_untiled_without_dropout():
    _assert_close(_run(_build(0.0, tile=TILE)), _run(_build(0.0)))


@needs_arch
def test_tiled_mlp_backward_reproduces_forward_dropout_masks():
    tiled = _run(_build(0.05, tile=TILE))
    ref = _run(_build(0.05, ref_tiles=True))
    _assert_close(tiled, ref)
    # the RNG stream after training is the same as with the plain tiles: backward recomputation
    # restores its own RNG copy and does not consume the global stream
    import torch
    assert torch.equal(tiled["rng"], ref["rng"])


@needs_arch
def test_tiled_mlp_saves_only_its_input_and_one_tile_at_a_time():
    """Without checkpointing, count what the MLP saves for backward: tiled = only its input x."""
    torch = _torch()
    from sft.memory import _TileTracker, tiled_forward

    pm = _build(0.05)
    mlp = pm.get_base_model().model.layers[0].mlp
    params = tuple(p for p in mlp.parameters() if p.requires_grad)
    x = torch.randn(1, SEQ, 128, requires_grad=True)

    def saved_bytes(fn):
        seen = {}

        def pack(t):
            if not isinstance(t, torch.nn.Parameter):
                seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
            return t
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            y = fn()
        return y, sum(seen.values())

    y_full, b_full = saved_bytes(lambda: mlp(x))
    y_tile, b_tile = saved_bytes(lambda: tiled_forward(mlp.forward, x, TILE, params))
    assert b_tile == x.numel() * 4          # only x (float32) is kept
    assert b_full > 5 * b_tile              # the untiled MLP keeps much more (expected ~ 10x here)
    _TileTracker.alive = _TileTracker.max_alive = 0
    y_tile.sum().backward()
    assert _TileTracker.max_alive == 1 and _TileTracker.alive == 0


@needs_arch
def test_tiled_mlp_no_grad_path_matches():
    torch = _torch()
    pm_t, pm_b = _build(0.05, tile=TILE), _build(0.05)
    pm_t.eval(); pm_b.eval()
    ids = torch.randint(0, 512, (1, SEQ), generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        a = pm_t.get_base_model().model(input_ids=ids, use_cache=False).last_hidden_state
        b = pm_b.get_base_model().model(input_ids=ids, use_cache=False).last_hidden_state
    assert _rel([a], [b]) <= TILE_RTOL


def test_apply_tiled_mlp_counts_and_is_idempotent():
    from sft.memory import apply_tiled_mlp

    class _M:
        def __init__(self):
            self.mlp = type("MLP", (), {"forward": lambda self, x: x, "parameters": lambda self: []})()
    layers = [_M(), _M(), _M()]
    assert apply_tiled_mlp(layers, 0) == 0
    assert apply_tiled_mlp(layers, 64) == 3
    assert apply_tiled_mlp(layers, 64) == 0           # already tiled


def test_remove_tiled_mlp_restores_the_class_forward():
    from sft.memory import apply_tiled_mlp, remove_tiled_mlp

    class MLP:
        def forward(self, x):
            return x

        def parameters(self):
            return []

    class Layer:
        def __init__(self):
            self.mlp = MLP()
    layers = [Layer(), Layer()]
    assert apply_tiled_mlp(layers, 64) == 2 and "forward" in vars(layers[0].mlp)
    assert remove_tiled_mlp(layers) == 2 and "forward" not in vars(layers[0].mlp)
    assert remove_tiled_mlp(layers) == 0
    assert apply_tiled_mlp(layers, 64) == 2          # can be applied again
