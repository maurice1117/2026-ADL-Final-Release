"""L1 GPU-memory options (refine-logs/L1_MEMORY_ENGINEERING_RESEARCH.md; E0, 2026-12-13).

Three independent switches in SFTConfig, all OFF by default (baseline behaviour unchanged):

* ``offload_activations`` -- move the tensors autograd saves OUTSIDE the gradient-checkpoint
  regions (i.e. each decoder layer's input hidden state, the "checkpoint boundary") to CPU memory
  during forward, and copy each one back when backward reaches that layer.  Built on PyTorch's
  ``torch.autograd.graph.saved_tensors_hooks`` with the same copy semantics as
  ``torch.autograd.graph.save_on_cpu``; adds (a) a size threshold so tiny tensors stay on the GPU
  and (b) a safe fallback from pinned to pageable host memory (pinned memory is limited on WSL:
  NVIDIA "CUDA on WSL User Guide", Known Limitations).  Numerically a no-op: only the storage
  location changes.  Requires gradient checkpointing: without it every intermediate tensor of
  every layer would be copied.
* ``mlp_tile`` -- compute each decoder layer's MLP in sequence tiles of ``mlp_tile`` tokens.  The
  MLP is token-wise, so tiles are independent.  In training the tiled forward runs under
  ``no_grad`` and saves only the MLP input; backward recomputes ONE tile at a time with its own
  small graph, back-propagates it and frees it before the next tile (ALST TiledMLP idea,
  arXiv:2506.13996).  Dropout masks are reproduced exactly in backward by restoring the RNG state
  captured at forward time.  Same maths; the dropout masks are drawn per tile, so with
  ``lora_dropout > 0`` the run is not bit-identical to an untiled run (statistically the same).
* ``mem_cap_gib`` -- ``torch.cuda.set_per_process_memory_fraction``: the caching allocator may hold
  at most this many GiB; beyond that it frees its unused cache and retries, then raises OOM.  Turns
  "silently spill to system memory on WSL" into a deterministic OOM at a fixed budget.  Saves
  nothing by itself; covers the allocator only (not the CUDA context / kernel images).

torch is imported lazily so that `sft.config` and planning code stay torch-free.
"""
from __future__ import annotations

import contextlib
import sys

GIB = 2 ** 30
OFFLOAD_MIN_BYTES = 1 << 20            # tensors below 1 MiB stay where they are (rotary tables, masks)
PIN_MODES = ("auto", "on", "off")


# ------------------------------------------------------------------ per-process cap ---

def cap_fraction(cap_gib: float, total_bytes: int) -> float:
    """Fraction of the device for a cap of ``cap_gib`` GiB (clamped to 1.0)."""
    if cap_gib <= 0:
        raise ValueError("cap_gib must be > 0")
    if total_bytes <= 0:
        raise ValueError("total_bytes must be > 0")
    return min(1.0, cap_gib * GIB / total_bytes)


def apply_mem_cap(cap_gib: float, torch=None, device: int = 0) -> dict:
    """Limit this process's caching allocator to ``cap_gib`` GiB.  0 = off (returns {})."""
    if not cap_gib:
        return {}
    if torch is None:
        import torch
    total = torch.cuda.get_device_properties(device).total_memory
    frac = cap_fraction(cap_gib, total)
    torch.cuda.set_per_process_memory_fraction(frac, device)
    info = {"mem_cap_gib": cap_gib, "fraction": frac, "device_total_gib": round(total / GIB, 3)}
    if frac >= 1.0:
        info["note"] = "cap >= device memory: no effective limit"
    return info


# ------------------------------------------------------------------ activation offload ---

def _pin_possible() -> bool:
    """Pinned host memory needs a CUDA runtime (separate function so CPU tests can patch it)."""
    import torch
    return torch.cuda.is_available()


class OffloadStats:
    def __init__(self):
        self.packed = 0          # tensors moved to host memory
        self.kept = 0            # tensors left in place (small / already on host)
        self.bytes = 0
        self.pinned_bytes = 0
        self.pageable_bytes = 0
        self.pin_fallbacks = 0   # pinned allocations that failed and fell back to pageable
        self.pin_disabled = False  # set by the first failure in "auto"; shared by later contexts

    def as_dict(self) -> dict:
        return {"packed": self.packed, "kept": self.kept, "gib": round(self.bytes / GIB, 3),
                "pinned_gib": round(self.pinned_bytes / GIB, 3),
                "pageable_gib": round(self.pageable_bytes / GIB, 3), "pin_fallbacks": self.pin_fallbacks}


def activation_offload(pin: str = "auto", min_bytes: int = OFFLOAD_MIN_BYTES, stats: OffloadStats | None = None,
                       offload_cpu_tensors: bool = False):
    """A ``saved_tensors_hooks`` context that keeps saved tensors in host memory until backward.

    pin = "on": pinned host memory (fast async copies), error if it cannot be allocated;
          "auto": try pinned, and on the first failure switch to pageable for every later tensor
                  that shares the same ``stats`` object (train.py / gate2 keep one per process;
                  logged once, counted in stats.pin_fallbacks);
          "off": pageable host memory only.
    ``offload_cpu_tensors`` is for CPU tests only: a CPU tensor is then copied to a fresh host
    buffer (so the original can be freed), exactly as a GPU tensor would be."""
    import torch

    if pin not in PIN_MODES:
        raise ValueError(f"pin must be one of {PIN_MODES}, got {pin!r}")
    st = stats if stats is not None else OffloadStats()

    def pack(t):
        nbytes = t.numel() * t.element_size() if t.layout == torch.strided else 0
        on_dev = t.device.type != "cpu"
        if t.layout != torch.strided or nbytes < min_bytes or not (on_dev or offload_cpu_tensors):
            st.kept += 1
            return ("keep", t)
        pinned = pin != "off" and not st.pin_disabled and _pin_possible()
        buf = None
        if pinned:
            try:
                buf = torch.empty(t.size(), dtype=t.dtype, layout=t.layout, pin_memory=True)
            except RuntimeError as e:
                if pin == "on":
                    raise
                st.pin_disabled = True
                pinned = False
                st.pin_fallbacks += 1
                print(f"[offload] pinned host memory unavailable ({e}); falling back to pageable",
                      file=sys.stderr, flush=True)
        if buf is None:
            buf = torch.empty(t.size(), dtype=t.dtype, layout=t.layout)
        buf.copy_(t, non_blocking=pinned)
        st.packed += 1
        st.bytes += nbytes
        if pinned:
            st.pinned_bytes += nbytes
        else:
            st.pageable_bytes += nbytes
        return ("host", t.device, buf, pinned)

    def unpack(p):
        if p[0] == "keep":
            return p[1]
        _, dev, buf, pinned = p
        return buf.to(dev, non_blocking=pinned)

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def backbone_context(cfg, stats: OffloadStats | None = None):
    """Context for the backbone forward: offload when cfg.offload_activations, else a no-op."""
    if getattr(cfg, "offload_activations", False):
        return activation_offload(pin=cfg.offload_pin, stats=stats)
    return contextlib.nullcontext()


# ------------------------------------------------------------------ sequence-tiled MLP ---

class _TileTracker:
    """Counts tile graphs alive at the same time during backward (for tests; expected max 1)."""
    alive = 0
    max_alive = 0


def _rng_state(device):
    import torch
    cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return torch.get_rng_state(), cuda


def _set_rng_state(device, st):
    import torch
    torch.set_rng_state(st[0])
    if st[1] is not None:
        torch.cuda.set_rng_state(st[1], device)


def _make_tiled_fn():
    import torch

    class TiledMLPFunction(torch.autograd.Function):
        """y = cat(fn(x[:, i:i+tile]) for each tile), keeping only x for backward."""

        @staticmethod
        def forward(ctx, fn, tile, x, *params):
            ctx.fn, ctx.tile = fn, tile
            ctx.rng = _rng_state(x.device)
            ctx.params = params
            with torch.no_grad():
                out = torch.cat([fn(x[:, i:i + tile]) for i in range(0, x.shape[1], tile)], dim=1)
            ctx.save_for_backward(x)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            (x,) = ctx.saved_tensors
            fn, tile = ctx.fn, ctx.tile
            gx = torch.empty_like(x) if x.requires_grad else None
            devices = ([x.device.index if x.device.index is not None else torch.cuda.current_device()]
                       if x.device.type == "cuda" else [])
            with torch.random.fork_rng(devices=devices):
                _set_rng_state(x.device, ctx.rng)
                for i in range(0, x.shape[1], tile):
                    xt = x[:, i:i + tile].detach().requires_grad_(x.requires_grad)
                    with torch.enable_grad():
                        yt = fn(xt)
                    _TileTracker.alive += 1
                    _TileTracker.max_alive = max(_TileTracker.max_alive, _TileTracker.alive)
                    targets = [yt]
                    torch.autograd.backward(targets, [grad_out[:, i:i + tile]])
                    if gx is not None:
                        gx[:, i:i + tile].copy_(xt.grad)
                    del yt, xt, targets          # this tile's graph is gone before the next one
                    _TileTracker.alive -= 1
            # parameter gradients were accumulated into .grad by autograd.backward above
            return (None, None, gx) + (None,) * len(ctx.params)

    return TiledMLPFunction


def tiled_forward(fn, x, tile: int, params=()):
    """Tiled version of the token-wise ``fn`` (shape [B, L, H] -> [B, L, H'])."""
    import torch
    if tile <= 0 or x.shape[1] <= tile:
        return fn(x)
    if not torch.is_grad_enabled():
        return torch.cat([fn(x[:, i:i + tile]) for i in range(0, x.shape[1], tile)], dim=1)
    return _make_tiled_fn().apply(fn, tile, x, *params)


def apply_tiled_mlp(layers, tile: int) -> int:
    """Patch ``layer.mlp.forward`` of every decoder layer to its tiled version.  Returns the count.

    The trainable parameters of the MLP are passed to the autograd Function so that autograd knows
    the output depends on them (their gradients are accumulated inside backward)."""
    if tile <= 0:
        return 0
    n = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or getattr(mlp, "_tiled", False):
            continue
        orig = mlp.forward
        params = tuple(p for p in mlp.parameters() if p.requires_grad)

        def forward(x, _orig=orig, _params=params):
            return tiled_forward(_orig, x, tile, _params)

        mlp.forward = forward
        mlp._tiled = True
        n += 1
    return n


def remove_tiled_mlp(layers) -> int:
    """Undo apply_tiled_mlp (the patched instance attribute hides the class method)."""
    n = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and getattr(mlp, "_tiled", False):
            del mlp.forward
            mlp._tiled = False
            n += 1
    return n


def describe(cfg) -> dict:
    """The memory switches as recorded in logs / gate2 json."""
    return {"offload_activations": bool(getattr(cfg, "offload_activations", False)),
            "offload_pin": getattr(cfg, "offload_pin", "auto"),
            "mlp_tile": int(getattr(cfg, "mlp_tile", 0)),
            "mem_cap_gib": float(getattr(cfg, "mem_cap_gib", 0.0))}
