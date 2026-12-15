"""Where is the GPU memory at the peak?  Analysis of a ``torch.cuda.memory._dump_snapshot()`` pickle
(e.g. R082m ``baseline_snapshot.pickle``).  CPU only; no GPU is touched.

    cd training && python -m sft.snapshot_report <snapshot.pickle> --out <dir> [--num-layers 32]

Writes ``<dir>/snapshot_report.json`` and ``<dir>/snapshot_report.md``.

Snapshot format (torch 2.11.0, ``torch/cuda/memory.py::_snapshot`` docstring and
``torch/cuda/_memory_viz.py::trace``):

* ``segments``: the allocator state at dump time -- ``address``, ``total_size``, ``stream``,
  ``allocated_size``, ``active_size``, ``blocks`` (``size``, ``requested_size``, ``address``,
  ``state`` in active_allocated / active_awaiting_free / inactive, ``frames``) and, in real dumps,
  ``device``.
* ``device_traces[d]``: TraceEntry dicts in order -- ``action`` (alloc, free_requested,
  free_completed, segment_alloc, segment_free, segment_map, segment_unmap, oom, snapshot, ...),
  ``addr`` (not for oom), ``size``, ``stream``, ``frames``; oom also has ``device_free``.
* frames: ``{"filename", "line", "name"}``, innermost call first (``_memory_viz._write_blocks``
  reverses them to print root-first).

Accounting follows the official ``_memory_viz.trace``: allocated += size on alloc, -= size on
free_completed.  The trace is a ring buffer (``max_entries``), so memory allocated before the
first recorded event (weights, LoRA, ...) is reconstructed from the end state:
``baseline = allocated in segments at dump time - net change over the trace``.  Reserved memory is
reconstructed the same way from segment_* events.

Attribution.  Frames carry only filename / line / function name -- no module path such as
``model.layers.7``.  So:

* each Python frame is resolved against the source line ranges of the INSTALLED code
  (``transformers ... modeling_qwen3_5``, ``peft.tuners.lora.layer``, ``sft.memory``,
  ``sft.losses``; matched by the last three path components, so lab paths resolve too).  The
  transformers / peft versions used here must match the lab's (recorded in the report; a frame
  whose function name disagrees with the resolved range is counted as a version-skew warning);
* the layer index comes from call ORDER: every new invocation of ``Qwen3_5DecoderLayer.forward``
  starts when that frame's line number goes back down (input_layernorm < attention < mlp <
  residual inside one call).  Forward invocations count 0..L-1 (or end at L-1 when the forward
  finished but its start fell out of the ring buffer); checkpoint recomputes run backwards, so the
  j-th recompute is layer L-1-j;
* phase: ``recompute`` when the stack contains ``torch/utils/checkpoint.py`` recompute_fn /
  unpack_hook; ``backward`` when it contains the tiled-MLP backward (= MLP backward), an
  autograd-engine C++ frame (``autograd::Engine`` / ``...Backward...``) or ``Tensor.backward``, and every event without
  a marker after the first backward event; ``forward`` otherwise.  Backward events that carry no
  Python stack belong to the layer most recently recomputed.  This also covers snapshots recorded
  with ``stacks="python"`` (R082m since 8d081fa), whose autograd-thread allocations have no frames
  at all: the first checkpoint recompute (chunked CE, then layer L-1) marks the start of backward;
* backward stage (the research question "MLP backward or attention backward"): an autograd event
  of layer k is in the MLP backward while tensors recomputed by layer k's MLP are still alive (MLP
  backward consumes and frees them before attention backward starts), in the attention backward
  once only attention tensors remain.  This is an inference from the allocation pattern, and the
  report says so.
"""
from __future__ import annotations

import argparse
import inspect
import json
import linecache
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

GIB = 2 ** 30
SCHEMA = "snapshot_report/1"

# (key, importable module) whose source ranges label frames.  Missing modules are skipped (warned).
CODE_MODULES = (
    ("qwen", "transformers.models.qwen3_5.modeling_qwen3_5"),
    ("peft_lora", "peft.tuners.lora.layer"),
    ("sft.memory", "sft.memory"),
    ("sft.losses", "sft.losses"),
)

DECODER = "qwen:Qwen3_5DecoderLayer.forward"
TEXT_MODEL = "qwen:Qwen3_5TextModel.forward"
LINEAR_ATTN = ("qwen:Qwen3_5GatedDeltaNet.", "qwen:Qwen3_5RMSNormGated.", "qwen:torch_chunk_gated_delta_rule",
               "qwen:torch_recurrent_gated_delta_rule", "qwen:causal_conv1d_fn", "qwen:causal_conv1d_update",
               "qwen:l2norm", "qwen:apply_mask_to_padding_states")
SELF_ATTN = ("qwen:Qwen3_5Attention.", "qwen:eager_attention_forward", "qwen:apply_rotary_pos_emb",
             "qwen:rotate_half", "qwen:repeat_kv")
MLP = ("qwen:Qwen3_5MLP.", "sft.memory:_make_tiled_fn", "sft.memory:tiled_forward", "sft.memory:apply_tiled_mlp")
ATTN_GROUP = ("linear_attn", "self_attn")


def _gib(b) -> float:
    return round(b / GIB, 3)


# ------------------------------------------------------------------ code map ---

def _norm_path(p: str) -> str:
    return str(p).replace("\\", "/")


def _suffix(p: str, n: int = 3) -> str:
    return "/".join(_norm_path(p).split("/")[-n:])


@dataclass
class CodeMap:
    """file suffix -> sorted [(start, end, label, def_name)] and the local file for source lines."""
    files: dict = field(default_factory=dict)       # suffix -> list of ranges
    local: dict = field(default_factory=dict)       # suffix -> local source path
    versions: dict = field(default_factory=dict)
    missing: list = field(default_factory=list)
    decoder_output_line: int | None = None          # last `residual + ...` line of DecoderLayer.forward
    _cache: dict = field(default_factory=dict)

    @classmethod
    def build(cls, modules=CODE_MODULES) -> "CodeMap":
        import importlib
        cm = cls()
        for key, modname in modules:
            try:
                mod = importlib.import_module(modname)
            except Exception as exc:                # noqa: BLE001 - optional dependency
                cm.missing.append(f"{modname}: {type(exc).__name__}: {exc}"[:200])
                continue
            cm.add_module(key, mod)
            if key == "qwen":
                cm.decoder_output_line = _last_residual_line(mod.Qwen3_5DecoderLayer.forward)
        for pkg in ("torch", "transformers", "peft"):
            try:
                cm.versions[pkg] = importlib.import_module(pkg).__version__
            except Exception:                       # noqa: BLE001
                cm.versions[pkg] = None
        return cm

    def add_module(self, key: str, mod) -> None:
        path = inspect.getsourcefile(mod)
        sfx = _suffix(path)
        ranges = []

        def add(label, obj):
            obj = inspect.unwrap(getattr(obj, "__func__", obj))
            try:
                lines, start = inspect.getsourcelines(obj)
            except (OSError, TypeError):
                return
            ranges.append((start, start + len(lines) - 1, f"{key}:{label}", obj.__name__))

        for name, obj in vars(mod).items():
            if getattr(obj, "__module__", None) != mod.__name__:
                continue
            if inspect.isclass(obj):
                for mname, m in vars(obj).items():
                    if inspect.isfunction(m) or isinstance(m, (staticmethod, classmethod)):
                        add(f"{name}.{mname}", m)
            elif inspect.isfunction(obj):
                add(name, obj)
        ranges.sort()
        self.files[sfx] = ranges
        self.local[sfx] = path

    def resolve(self, filename: str, line: int):
        """(label, def_name, local_path) of the innermost known definition containing the line, or None."""
        k = (filename, line)
        if k in self._cache:
            return self._cache[k]
        hit = None
        sfx = _suffix(filename)
        ranges = self.files.get(sfx)
        if ranges:
            best = None
            for s, e, label, dname in ranges:
                if s <= line <= e and (best is None or e - s < best[1] - best[0]):
                    best = (s, e, label, dname)
            if best:
                hit = (best[2], best[3], self.local[sfx])
        self._cache[k] = hit
        return hit

    def source_line(self, local_path: str, line: int) -> str:
        return linecache.getline(local_path, line)


def _last_residual_line(func):
    """The layer OUTPUT is the last residual add before `return` (the earlier one is mid-layer)."""
    try:
        lines, start = inspect.getsourcelines(inspect.unwrap(func))
    except (OSError, TypeError):
        return None
    hits = [start + k for k, ln in enumerate(lines) if re.search(r"residual\s*\+|\+\s*residual", ln)]
    return hits[-1] if hits else None


# ------------------------------------------------------------------ frame classification ---

@dataclass
class FrameInfo:
    decoder_line: int | None = None
    recompute: bool = False
    backward: bool = False
    submodule: str = "other"
    has_python: bool = False
    skew: int = 0                                  # resolved frames whose def name disagrees


def _is_backward_cpp(name: str) -> bool:
    return "autograd::Engine" in name or "evaluate_function" in name or bool(re.search(r"Backward\d*::apply", name))


def classify_frames(frames, cm: CodeMap) -> FrameInfo:
    info = FrameInfo()
    resolved = []                                  # innermost first: (label, frame, local_path)
    inner_torch = []                               # torch python files seen before the first resolved frame
    for f in frames or []:
        fn, name, line = _norm_path(f.get("filename", "")), f.get("name", ""), f.get("line", 0)
        if fn.endswith(".py"):
            info.has_python = True
        if fn.endswith("utils/checkpoint.py") and name in ("recompute_fn", "unpack_hook"):
            info.recompute = True
        if (fn.endswith("torch/_tensor.py") and name == "backward") or \
                (fn.endswith("torch/autograd/__init__.py") and name == "backward") or _is_backward_cpp(name):
            info.backward = True
        r = cm.resolve(fn, line) if fn.endswith(".py") else None
        if r:
            label, dname, local = r
            if dname != name and not label.startswith(("sft.memory:", "sft.losses:")):
                info.skew += 1                      # nested defs live in sft.* only
            resolved.append((label, f, local))
        elif not resolved and fn.endswith(".py"):
            inner_torch.append(fn)
    for label, f, _ in resolved:
        if label == DECODER and info.decoder_line is None:
            info.decoder_line = f["line"]
        if label == "sft.memory:_make_tiled_fn" and f["name"] == "backward":
            info.backward = True                   # tiled MLP: per-tile recompute + backward = MLP backward
    info.submodule = _submodule(resolved, inner_torch, cm)
    if info.submodule == "residual" and info.decoder_line is not None and info.decoder_line == cm.decoder_output_line:
        info.submodule = "layer_output"            # this layer's output = the next layer's checkpointed input
    if info.submodule == "offload_unpack":
        info.backward = True
    return info


def _group_of(label: str):
    if label.startswith(MLP):
        return "mlp"
    if label.startswith(LINEAR_ATTN):
        return "linear_attn"
    if label.startswith(SELF_ATTN):
        return "self_attn"
    return None


def _submodule(resolved, inner_torch, cm: CodeMap) -> str:
    lora = None
    for i, (label, f, local) in enumerate(resolved):
        if label.startswith("sft.losses:chunked_ce_sum"):
            return "chunked_ce_sum"
        if label.startswith("sft.memory:activation_offload"):
            return "offload_unpack" if f["name"] == "unpack" else "offload_pack"
        if label.startswith("peft_lora:"):
            src = cm.source_line(local, f["line"])
            if "lora_" in src:                      # result + lora_B(lora_A(dropout(x))) * scaling
                before = inner_torch if i == 0 else []
                if any(p.endswith("nn/modules/dropout.py") for p in before):
                    lora = "lora_dropout"           # dropout(x): a copy of the module input
                elif any(p.endswith("nn/modules/linear.py") for p in before):
                    lora = "lora_A/B"               # lora_A / lora_B outputs
                else:
                    lora = "lora_add"               # * scaling and result + ...: output-sized
            continue                                # base_layer line: the parent module owns it
        g = _group_of(label)
        if g:
            return f"{g}.{lora}" if lora else g
        if lora:
            return lora
        if label.startswith("qwen:Qwen3_5RMSNorm."):
            in_layer = any(lb == DECODER for lb, _, _ in resolved[i:])
            return "norm" if in_layer else "final_norm"
        if label.startswith("qwen:Qwen3_5TextRotaryEmbedding."):
            return "rotary"
        if label == DECODER:
            return "residual"
        if label == TEXT_MODEL:
            return "embed" if any(p.endswith("nn/modules/sparse.py") for p in inner_torch) else "model_other"
    return lora or "other"


# ------------------------------------------------------------------ pass 1: who allocated what ---

@dataclass
class Tagged:
    layer: str
    submodule: str
    phase: str


def _invocations(events, infos):
    """Split DecoderLayer.forward calls (forward and recompute) by the line-number reset rule."""
    invs = []                                       # dicts: kind, first, last
    ev_inv = {}
    prev_line = None
    for i, ev in enumerate(events):
        info = infos.get(i)
        if info is None or info.decoder_line is None:
            continue
        kind = "recompute" if info.recompute else "forward"
        if not invs or invs[-1]["kind"] != kind or info.decoder_line < prev_line:
            invs.append({"kind": kind, "first": i, "last": i})
        invs[-1]["last"] = i
        prev_line = info.decoder_line
        ev_inv[i] = len(invs) - 1
    return invs, ev_inv


def tag_events(events, cm: CodeMap, num_layers: int):
    """Per alloc / oom event index -> Tagged, plus the layer bookkeeping for the report."""
    infos = {i: classify_frames(ev.get("frames"), cm) for i, ev in enumerate(events)
             if ev.get("action") in ("alloc", "oom")}
    invs, ev_inv = _invocations(events, infos)
    fwd = [k for k, v in enumerate(invs) if v["kind"] == "forward"]
    rec = [k for k, v in enumerate(invs) if v["kind"] == "recompute"]
    first_bwd = next((i for i in sorted(infos) if infos[i].backward or infos[i].recompute), None)
    last_fwd_ev = invs[fwd[-1]]["last"] if fwd else None
    fwd_complete = bool(fwd) and any(
        i > last_fwd_ev and (infos[i].submodule in ("final_norm", "chunked_ce_sum") or infos[i].backward
                             or infos[i].recompute) for i in infos)
    warnings = []
    if len(fwd) > num_layers or len(rec) > num_layers:
        warnings.append(f"{len(fwd)} forward / {len(rec)} recompute decoder-layer calls for {num_layers} layers: "
                        "more than one forward+backward in the trace?  Layer indices wrap modulo num_layers.")
    if fwd_complete and len(fwd) < num_layers:
        basis = "forward finished; its start fell out of the trace: forward calls counted back from the last layer"
        fwd_layer = {k: (num_layers - len(fwd) + j) % num_layers for j, k in enumerate(fwd)}
    else:
        basis = "forward calls counted from layer 0" + ("" if fwd_complete else " (forward did not finish in the trace)")
        fwd_layer = {k: j % num_layers for j, k in enumerate(fwd)}
    rec_layer = {k: (num_layers - 1 - j) % num_layers for j, k in enumerate(rec)}
    inv_layer = {**fwd_layer, **rec_layer}
    rec_starts = [(invs[k]["first"], inv_layer[k]) for k in rec]

    tags = {}
    cur_rec = None                                  # layer of the latest recompute call so far
    rec_ptr = 0
    for i in sorted(infos):
        info = infos[i]
        while rec_ptr < len(rec_starts) and rec_starts[rec_ptr][0] <= i:
            cur_rec = rec_starts[rec_ptr][1]
            rec_ptr += 1
        in_bwd = first_bwd is not None and i >= first_bwd
        phase = "recompute" if info.recompute else ("backward" if (info.backward or in_bwd) else "forward")
        if info.submodule == "chunked_ce_sum" or info.submodule == "final_norm":
            layer = "head"
        elif i in ev_inv:
            layer = f"model.layers.{inv_layer[ev_inv[i]]}"
        elif info.submodule == "offload_unpack":       # copied back just before that layer's recompute
            nxt = rec_starts[rec_ptr][1] if rec_ptr < len(rec_starts) else None
            layer = f"model.layers.{nxt}" if nxt is not None else "?"
        elif phase == "forward":
            if fwd and i > last_fwd_ev:
                layer = "head"
            elif not fwd or i < invs[fwd[0]]["first"]:
                layer = "pre"
            else:
                layer = "model"
        else:
            layer = f"model.layers.{cur_rec}" if cur_rec is not None else "head"
        sub = info.submodule
        if sub == "other" and not info.has_python and phase != "forward":
            sub = "autograd(no python stack)"
        tags[i] = Tagged(layer, sub, phase)
    meta = {"num_layers": num_layers, "forward_calls": len(fwd), "recompute_calls": len(rec),
            "forward_complete": fwd_complete, "forward_index_basis": basis,
            "first_backward_event": first_bwd,
            "frames_version_skew": sum(v.skew for v in infos.values()),
            "frames_resolved_events": sum(1 for v in infos.values() if v.submodule != "other")}
    return tags, meta, warnings


# ------------------------------------------------------------------ pass 2: replay ---

def _group(sub: str):
    head = sub.split(".")[0]
    if head == "mlp":
        return "mlp"
    if head in ATTN_GROUP:
        return "attn"
    return None


def _stage(tag: Tagged, live_rec) -> str:
    if tag.phase == "forward":
        return "head_forward" if tag.layer == "head" else "forward"
    if tag.layer == "head":
        return "head_" + tag.phase
    if tag.phase == "recompute":
        return "recompute"
    g = _group(tag.submodule)
    if g == "mlp":
        return "mlp_backward"
    if g == "attn":
        return "attention_backward"
    if live_rec.get((tag.layer, "mlp"), 0) > 0:
        return "mlp_backward"
    if live_rec.get((tag.layer, "attn"), 0) > 0:
        return "attention_backward"
    return "backward_other"


@dataclass
class Block:
    size: int
    tag: Tagged
    event: int


def end_state(snapshot, device: int):
    segs = [s for s in snapshot.get("segments", []) if s.get("device", device) == device]
    alloc = sum(b["size"] for s in segs for b in s.get("blocks", [])
                if b.get("state") in ("active_allocated", "active_awaiting_free"))
    reserved = sum(s.get("total_size", 0) for s in segs)
    return alloc, reserved


SEG_PLUS = ("segment_alloc", "segment_map")
SEG_MINUS = ("segment_free", "segment_unmap")


def replay(events, tags, base_alloc, base_reserved, stop_at=None):
    """Replay events[0..stop_at] (inclusive; None = all).  Returns the state and the timeline maxima."""
    alive: dict = {}
    pretrace_freed = 0
    alloc, reserved = base_alloc, base_reserved
    peak = (base_alloc, -1)
    peak_res = (base_reserved, -1, base_alloc)
    live_rec: dict = defaultdict(int)
    stage_peaks: dict = {}
    unknown_frees = 0
    end = len(events) if stop_at is None else stop_at + 1
    for i in range(end):
        ev = events[i]
        a = ev.get("action")
        if a == "alloc":
            t = tags[i]
            alive[ev["addr"]] = Block(ev["size"], t, i)
            alloc += ev["size"]
            if t.phase == "recompute" and _group(t.submodule):
                live_rec[(t.layer, _group(t.submodule))] += ev["size"]
            st = _stage(t, live_rec)
            if alloc > stage_peaks.get(st, (-1,))[0]:
                stage_peaks[st] = (alloc, i, t.layer)
            if alloc > peak[0]:
                peak = (alloc, i)
        elif a == "free_completed":
            alloc -= ev["size"]
            b = alive.pop(ev["addr"], None)
            if b is None:
                pretrace_freed += ev["size"]
                unknown_frees += 1
            elif b.tag.phase == "recompute" and _group(b.tag.submodule):
                live_rec[(b.tag.layer, _group(b.tag.submodule))] -= b.size
        elif a in SEG_PLUS:
            reserved += ev["size"]
        elif a in SEG_MINUS:
            reserved -= ev["size"]
        if reserved > peak_res[0]:
            peak_res = (reserved, i, alloc)
    return {"alive": alive, "alloc": alloc, "reserved": reserved, "pretrace_alive": base_alloc - pretrace_freed,
            "peak": peak, "peak_reserved": peak_res, "stage_peaks": stage_peaks, "unknown_frees": unknown_frees,
            "live_rec": dict(live_rec)}


def breakdown(state, top: int, hidden_bytes_per_token: int):
    cats = defaultdict(lambda: [0, 0])
    by_sub = defaultdict(lambda: [0, 0])
    by_layer = defaultdict(int)
    for b in state["alive"].values():
        t = b.tag
        for d, k in ((cats, (t.layer, t.submodule, t.phase)), (by_sub, (t.submodule, t.phase))):
            d[k][0] += b.size
            d[k][1] += 1
        by_layer[t.layer] += b.size
    pre = state["pretrace_alive"]
    rows = [{"layer": k[0], "submodule": k[1], "phase": k[2], "bytes": v[0], "gib": _gib(v[0]), "count": v[1]}
            for k, v in cats.items()]
    rows.append({"layer": "pre-trace", "submodule": "(allocated before the first recorded event)",
                 "phase": "-", "bytes": pre, "gib": _gib(pre), "count": None})
    rows.sort(key=lambda r: (-r["bytes"], r["layer"], r["submodule"]))
    subs = sorted(({"submodule": k[0], "phase": k[1], "bytes": v[0], "gib": _gib(v[0]), "count": v[1]}
                   for k, v in by_sub.items()), key=lambda r: (-r["bytes"], r["submodule"]))
    layers = sorted(({"layer": k, "bytes": v, "gib": _gib(v)} for k, v in by_layer.items()),
                    key=lambda r: (-r["bytes"], r["layer"]))
    # checkpoint boundaries: forward-phase layer outputs (DecoderLayer's last residual add) + the
    # embedding output, still alive.  Under checkpointing nothing else from the forward survives a layer.
    bnd = [b for b in state["alive"].values()
           if b.tag.phase == "forward" and b.tag.submodule in ("layer_output", "embed")]
    sizes = defaultdict(int)
    for b in bnd:
        sizes[b.size] += 1
    common = max(sizes.items(), key=lambda kv: (kv[1], kv[0]))[0] if sizes else None
    boundaries = {"count": len(bnd), "bytes": sum(b.size for b in bnd), "gib": _gib(sum(b.size for b in bnd)),
                  "block_bytes": common,
                  "implied_seq_len": (common // hidden_bytes_per_token) if common else None,
                  "layers": sorted({b.tag.layer for b in bnd})}
    return {"total_bytes": state["alloc"], "total_gib": _gib(state["alloc"]), "pretrace_bytes": pre,
            "top_categories": rows[:top], "by_submodule_phase": subs, "by_layer": layers,
            "checkpoint_boundaries": boundaries}


def _frames_text(frames, n=12):
    try:
        from torch.cuda._memory_viz import _frames_fmt   # the official formatter / filter
        out = _frames_fmt(frames or [])
    except Exception:                                   # noqa: BLE001 - torch not installed
        out = [f"{_norm_path(f['filename']).split('/')[-1]}:{f['line']}:{f['name']}" for f in frames or []]
    return out[:n]


def _event_desc(events, tags, i, live_rec=None):
    ev = events[i]
    t = tags.get(i)
    d = {"index": i, "action": ev.get("action"), "size": ev.get("size"),
         "frames": _frames_text(ev.get("frames"))}
    if t:
        d.update(layer=t.layer, submodule=t.submodule, phase=t.phase)
        if live_rec is not None:
            d["stage"] = _stage(t, live_rec)
    return d


STAGE_ZH = {"mlp_backward": "MLP backward", "attention_backward": "attention backward",
            "recompute": "checkpoint 重算（backward 內的 forward）", "forward": "forward",
            "head_forward": "head（final norm／chunked CE）forward", "head_backward": "head backward",
            "head_recompute": "head 重算（chunked CE）", "backward_other": "backward（無法歸到 MLP 或 attention）"}


def analyze(snapshot, *, device=None, num_layers: int = 32, hidden_size: int = 2560, dtype_bytes: int = 2,
            top: int = 20, code_map: CodeMap | None = None) -> dict:
    traces = snapshot.get("device_traces") or []
    if device is None:
        device = max(range(len(traces)), key=lambda d: len(traces[d])) if traces else 0
    events = traces[device] if device < len(traces) else []
    cm = code_map or CodeMap.build()
    tags, meta, warnings = tag_events(events, cm, num_layers)
    end_alloc, end_res = end_state(snapshot, device)
    net_alloc = sum(e["size"] for e in events if e.get("action") == "alloc") - \
        sum(e["size"] for e in events if e.get("action") == "free_completed")
    net_res = sum(e["size"] for e in events if e.get("action") in SEG_PLUS) - \
        sum(e["size"] for e in events if e.get("action") in SEG_MINUS)
    base_alloc, base_res = end_alloc - net_alloc, end_res - net_res
    if base_alloc < 0:
        warnings.append(f"reconstructed pre-trace allocated is negative ({base_alloc}); segments and trace disagree")
    full = replay(events, tags, base_alloc, base_res)
    hb = hidden_size * dtype_bytes
    rep = {"schema": SCHEMA, "device": device, "n_events": len(events),
           "code_map": {"versions": cm.versions, "files": sorted(cm.files), "missing": cm.missing},
           "layers": meta, "baseline": {"allocated_bytes": base_alloc, "allocated_gib": _gib(base_alloc),
                                        "reserved_bytes": base_res, "reserved_gib": _gib(base_res)},
           "end": {"allocated_bytes": end_alloc, "reserved_bytes": end_res},
           "trace_start_truncated": full["unknown_frees"] > 0, "unknown_frees": full["unknown_frees"]}
    if meta["frames_version_skew"]:
        warnings.append(f"{meta['frames_version_skew']} frames resolved to a definition with another name: the "
                        f"installed code ({cm.versions}) may differ from the code that produced the snapshot")
    if cm.missing:
        warnings.append(f"code map incomplete: {cm.missing}")
    peak_bytes, peak_i = full["peak"]
    if peak_i >= 0:
        st = replay(events, tags, base_alloc, base_res, stop_at=peak_i)
        rep["peak"] = {"event_index": peak_i, "allocated_bytes": peak_bytes, "allocated_gib": _gib(peak_bytes),
                       "reserved_bytes": st["reserved"], "reserved_gib": _gib(st["reserved"]),
                       "event": _event_desc(events, tags, peak_i, st["live_rec"]),
                       "live": breakdown(st, top, hb)}
    else:
        rep["peak"] = None
        warnings.append("no allocation in the trace raised allocated memory above the pre-trace level")
    res_b, res_i, res_alloc = full["peak_reserved"]
    rep["peak_reserved"] = {"event_index": res_i, "reserved_bytes": res_b, "reserved_gib": _gib(res_b),
                            "allocated_bytes_then": res_alloc}
    ooms = [i for i, e in enumerate(events) if e.get("action") == "oom"]
    if ooms:
        k = ooms[-1]
        st = replay(events, tags, base_alloc, base_res, stop_at=k - 1) if k > 0 else \
            {"alive": {}, "alloc": base_alloc, "reserved": base_res, "pretrace_alive": base_alloc, "live_rec": {}}
        ev = events[k]
        rep["oom"] = {"event_index": k, "n_oom_events": len(ooms), "is_last_event": k == len(events) - 1,
                      "requested_bytes": ev.get("size"), "requested_gib": _gib(ev.get("size") or 0),
                      "device_free_bytes": ev.get("device_free"),
                      "allocated_before_bytes": st["alloc"], "allocated_before_gib": _gib(st["alloc"]),
                      "reserved_before_bytes": st["reserved"], "reserved_before_gib": _gib(st["reserved"]),
                      "event": _event_desc(events, tags, k, st["live_rec"]), "live": breakdown(st, top, hb)}
    else:
        rep["oom"] = None
    rep["stage_peaks"] = {s: {"allocated_bytes": v[0], "allocated_gib": _gib(v[0]), "event_index": v[1], "layer": v[2]}
                          for s, v in sorted(full["stage_peaks"].items(), key=lambda kv: -kv[1][0])}
    rep["questions"] = _questions(rep)
    rep["warnings"] = warnings
    return rep


def _questions(rep) -> dict:
    q = {}
    where = rep["oom"] if rep.get("oom") else rep.get("peak")
    label = "OOM 前一刻" if rep.get("oom") else "峰值"
    if where:
        e = where["event"]
        st = e.get("stage")
        q["peak_stage"] = st
        q["peak_stage_text"] = (f"{label}落在 {STAGE_ZH.get(st, st)}（{e.get('layer')}，{e.get('submodule')}，"
                                f"{e.get('phase')}）")
        b = where["live"]["checkpoint_boundaries"]
        q["checkpoint_boundaries"] = b
        tot = where["live"]["total_bytes"]
        q["checkpoint_boundaries_text"] = (f"{label}存活的 checkpoint 邊界（每層輸入 [1, L, hidden] bf16）："
                                           f"{b['count']} 個、{b['gib']} GiB"
                                           f"（佔當時 allocated {round(100 * b['bytes'] / tot, 1) if tot else 0}%）"
                                           + (f"；單塊 {b['block_bytes']} B → L ≈ {b['implied_seq_len']}"
                                              if b["block_bytes"] else ""))
    sp = rep.get("stage_peaks") or {}
    mlp, att = sp.get("mlp_backward"), sp.get("attention_backward")
    if mlp or att:
        m = mlp["allocated_bytes"] if mlp else -1
        a = att["allocated_bytes"] if att else -1
        q["mlp_vs_attention"] = "mlp_backward" if m >= a else "attention_backward"
        q["mlp_vs_attention_text"] = (f"backward 期間 allocated 最高：MLP backward {_gib(max(m, 0))} GiB"
                                      f"（{mlp['layer'] if mlp else '-'}）vs attention backward {_gib(max(a, 0))} GiB"
                                      f"（{att['layer'] if att else '-'}）→ 較高的是 "
                                      f"{'MLP' if m >= a else 'attention'} backward（推斷，見方法說明）")
    return q


# ------------------------------------------------------------------ output ---

def render_md(rep, src: str = "") -> str:
    L = [f"# GPU memory snapshot 報告", ""]
    if src:
        L += [f"- snapshot：`{src}`"]
    L += [f"- device {rep['device']}，{rep['n_events']} 個 trace 事件；trace 起點被截斷："
          f"{'是' if rep['trace_start_truncated'] else '否'}（釋放了 trace 內沒配置過的位址 {rep['unknown_frees']} 次）",
          f"- 程式碼對照：{rep['code_map']['versions']}；層數 {rep['layers']['num_layers']}，"
          f"forward 呼叫 {rep['layers']['forward_calls']}、重算 {rep['layers']['recompute_calls']}；"
          f"{rep['layers']['forward_index_basis']}",
          f"- trace 前已配置（權重、LoRA 等）：allocated {rep['baseline']['allocated_gib']} GiB，"
          f"reserved {rep['baseline']['reserved_gib']} GiB", ""]
    q = rep["questions"]
    L += ["## 研究問題", ""]
    for k in ("peak_stage_text", "mlp_vs_attention_text", "checkpoint_boundaries_text"):
        if k in q:
            L.append(f"- {q[k]}")
    L += ["", "（層號由 DecoderLayer.forward 的呼叫順序推得；MLP／attention backward 由「該層 MLP 重算張量是否仍存活」"
          "推斷，不是 frame 直接標示。）", ""]
    if rep.get("peak"):
        p = rep["peak"]
        L += ["## 峰值", "", f"- allocated {p['allocated_gib']} GiB（事件 #{p['event_index']}），"
              f"同時 reserved {p['reserved_gib']} GiB",
              f"- 觸發配置：{p['event']}", ""]
        L += _live_md(p["live"])
    rp = rep["peak_reserved"]
    L += [f"- reserved 峰值 {rp['reserved_gib']} GiB（事件 #{rp['event_index']}，當時 allocated "
          f"{_gib(rp['allocated_bytes_then'])} GiB）", ""]
    if rep.get("oom"):
        o = rep["oom"]
        L += ["## OOM 前一刻", "",
              f"- OOM 事件 #{o['event_index']}（共 {o['n_oom_events']} 次；是否最後一個事件：{o['is_last_event']}）："
              f"要求 {o['requested_gib']} GiB，CUDA 回報 free {o['device_free_bytes']} B",
              f"- OOM 前 allocated {o['allocated_before_gib']} GiB，reserved {o['reserved_before_gib']} GiB",
              f"- 失敗的配置：{o['event']}", ""]
        L += _live_md(o["live"])
    L += ["## 各階段的 allocated 最高點", "", "| 階段 | GiB | 層 | 事件 |", "|---|---:|---|---:|"]
    for s, v in rep["stage_peaks"].items():
        L.append(f"| {STAGE_ZH.get(s, s)} | {v['allocated_gib']} | {v['layer']} | {v['event_index']} |")
    if rep["warnings"]:
        L += ["", "## 警告", ""] + [f"- {w}" for w in rep["warnings"]]
    return "\n".join(L) + "\n"


def _live_md(live) -> list:
    L = [f"存活 {live['total_gib']} GiB，前 {len(live['top_categories'])} 大類別：", "",
         "| 層 | 子模組 | 階段 | GiB | 區塊數 |", "|---|---|---|---:|---:|"]
    for r in live["top_categories"]:
        L.append(f"| {r['layer']} | {r['submodule']} | {r['phase']} | {r['gib']} | {r['count'] if r['count'] is not None else '-'} |")
    L += ["", "依子模組 × 階段（所有層合計）：", "", "| 子模組 | 階段 | GiB | 區塊數 |", "|---|---|---:|---:|"]
    for r in live["by_submodule_phase"]:
        L.append(f"| {r['submodule']} | {r['phase']} | {r['gib']} | {r['count']} |")
    b = live["checkpoint_boundaries"]
    L += ["", f"checkpoint 邊界：{b['count']} 個、{b['gib']} GiB，單塊 {b['block_bytes']} B，"
          f"推得 L ≈ {b['implied_seq_len']}", ""]
    return L


def load_snapshot(path) -> dict:
    import pickle
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, list):                         # segments-only dump (as _memory_viz handles it)
        data = {"segments": data, "device_traces": []}
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sft.snapshot_report", description=__doc__.splitlines()[0])
    ap.add_argument("snapshot")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", type=int, default=None, help="default: the device with the most trace events")
    ap.add_argument("--num-layers", type=int, default=32, help="Qwen3.5-4B: 32 decoder layers")
    ap.add_argument("--hidden-size", type=int, default=2560)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args(argv)
    rep = analyze(load_snapshot(a.snapshot), device=a.device, num_layers=a.num_layers,
                  hidden_size=a.hidden_size, top=a.top)
    rep["snapshot"] = str(a.snapshot)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "snapshot_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str),
                                              encoding="utf-8")
    (out / "snapshot_report.md").write_text(render_md(rep, str(a.snapshot)), encoding="utf-8")
    print(json.dumps(rep["questions"], ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
