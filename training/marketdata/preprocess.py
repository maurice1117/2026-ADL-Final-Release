"""Per-turn SFT sample construction from the official trajectories (format-level processing only).

Each *assistant turn* of a trajectory becomes one sample:

    prompt  = system prompt (verbatim) + the last `window_turns` past turns + this turn's observation
    target  = this turn's assistant message (loss is computed on it only)

which is exactly what `adlmarket.policies.LLMPolicy.decide` sends at inference time
(system, then `history[-history_turns:]` flattened, then the new observation; a past turn is
`[user obs, assistant(+tool_calls), tool result]`; tools travel as native function schemas).

What this module does / does not do (user decisions of 2026-12-07, ticket 07):
  * drops structurally invalid records (e.g. `assistant_empty`) -- by schema, never by outcome;
  * drops `reasoning_content` and `<think>` blocks everywhere (thinking is off at inference);
  * keeps the system prompt text untouched (persona, old history-window wording);
  * `train: false` turns and turns with an invalid tool call produce no sample but stay in the
    context of later turns;
  * converts tool-call `arguments` from OpenAI JSON strings to dicts (the form Qwen3.5's chat
    template renders as the qwen3_coder XML) -- switch off with convert=False;
  * splits train/val by `id` prefix; samples longer than max_len are counted and dropped.
No strategy / outcome filtering, rewriting or re-weighting. stdlib only (tokenizer optional).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from .audit import dist
from .qwen3_coder import check_tool_calls, render_tool_call
from .validation import ROLES, validate_records

IGNORE_INDEX = -100
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)
_HISTORY_RE = re.compile(r"Only the last (\d+) turns")
_PRODUCT_RE = re.compile(r'"product_id":\s*"([^"]+)"')
_PREFIX_RE = re.compile(r"^([0-9a-zA-Z]+)-([0-9a-zA-Z]+)$")


@dataclass(frozen=True)
class PreprocessConfig:
    window_turns: int = 6          # configs/economy.yaml history_turns
    max_len: int = 16384           # tokens per sample (prompt + target); longer -> dropped
    convert: bool = True           # tool-call arguments JSON string -> dict
    val_fraction: float = 0.05
    seed: int = 0


# ------------------------------------------------------------------ record cleaning ---

def strip_think(text):
    """Remove <think>…</think> (and an orphan leading `…</think>`). Returns (text, changed)."""
    if not isinstance(text, str):
        return text, False
    out = _THINK_BLOCK.sub("", text)
    if "</think>" in out:
        out = out.rsplit("</think>", 1)[1]
    if out == text:
        return text, False
    return out.strip(), True


def segment_turns(messages) -> list[list[int]]:
    """Message indices per turn. A turn starts at a `user` message (the observation) and runs
    until the next one. messages[0] is the system prompt and belongs to no turn."""
    turns: list[list[int]] = []
    for i, m in enumerate(messages):
        if i == 0:
            continue
        if m.get("role") == "user" or not turns:
            turns.append([])
        turns[-1].append(i)
    return turns


def _convert_calls(tool_calls, counters):
    out = []
    for tc in tool_calls:
        fn = dict(tc.get("function") or {})
        raw = fn.get("arguments")
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                fn["arguments"] = parsed
                counters["tool_calls_converted"] += 1
            else:
                fn["arguments"] = {}          # unusable call: kept in context, emptied so the template renders
                counters["tool_calls_neutralised_in_context"] += 1
        out.append({**tc, "function": fn})
    return out


def _clean_assistant(m, convert, counters):
    new = {"role": "assistant", "content": m.get("content")}
    if m.get("reasoning_content"):
        counters["reasoning_content_dropped"] += 1
    text, changed = strip_think(m.get("content"))
    if changed:
        counters["think_blocks_removed"] += 1
        new["content"] = text if text else None
    if m.get("tool_calls"):
        new["tool_calls"] = (_convert_calls(m["tool_calls"], counters) if convert
                             else m["tool_calls"])
    return new


def clean_record(rec, cfg: PreprocessConfig, counters: Counter, drops: Counter) -> dict:
    """Return the cleaned record plus its eligible sample turns (before the max_len check):
    {"id","role","tools","messages","outcome","history_window_declared","candidate_turns"}."""
    msgs = rec["messages"]
    checks = {c.message_index: c for c in check_tool_calls(rec)}
    cleaned = []
    for m in msgs:
        if m.get("role") == "assistant":
            cleaned.append(_clean_assistant(m, cfg.convert, counters))
        else:
            cleaned.append(m)
    candidates = []
    for k, idxs in enumerate(segment_turns(msgs)):
        roles = [msgs[i]["role"] for i in idxs]
        a_idx = [i for i in idxs if msgs[i]["role"] == "assistant"]
        if roles[0] != "user" or len(a_idx) != 1 or roles[1] != "assistant":
            drops["irregular_turn"] += 1
            continue
        i = a_idx[0]
        counters["assistant_turns"] += 1
        if msgs[i].get("train") is False:
            drops["train_false"] += 1
            continue
        chk = checks.get(i)
        if chk is None or not chk.ok:
            drops["invalid_tool_call"] += 1
            for p in (chk.problems if chk else ["no_check"]):
                counters[f"invalid_tool_call:{p}"] += 1
            continue
        candidates.append(k)
    mm = _HISTORY_RE.search(msgs[0].get("content") or "")
    return {"id": rec["id"], "role": rec["role"], "tools": rec["tools"], "messages": cleaned,
            "outcome": rec["outcome"],
            "history_window_declared": int(mm.group(1)) if mm else None,
            "candidate_turns": candidates}


def build_sample(rec: dict, turn: int, window_turns: int, turns=None) -> dict:
    """The inference-time prompt of turn `turn`: system + last `window_turns` past turns + the
    observation of this turn; `target` is the assistant message to learn."""
    msgs = rec["messages"]
    turns = turns or segment_turns(msgs)
    past = [msgs[i] for t in turns[max(0, turn - window_turns):turn] for i in t]
    cur = turns[turn]
    return {"id": f"{rec['id']}#t{turn}", "record_id": rec["id"], "role": rec["role"],
            "turn": turn, "window_turns_shown": min(window_turns, turn), "tools": rec["tools"],
            "messages": [msgs[0], *past, msgs[cur[0]]], "target": msgs[cur[1]]}


def iter_samples(rec: dict, window_turns: int):
    """Samples of one cleaned record (its `samples` entries, after the max_len check)."""
    turns = segment_turns(rec["messages"])
    for s in rec["samples"]:
        yield build_sample(rec, s["turn"], window_turns, turns)


# ------------------------------------------------------------------ tokenisation ---

def approx_sample_tokens(sample) -> int:
    n = len(json.dumps(sample["tools"], ensure_ascii=False))
    for m in [*sample["messages"], sample["target"]]:
        n += len(json.dumps(m, ensure_ascii=False))
    return int(n / 3.5)


approx_sample_tokens.name = "approx_chars_over_3.5"


class PrefixMismatch(RuntimeError):
    """The chat template did not render prompt+target as an extension of the prompt."""


class ChatTemplateTokenizer:
    """Tokenise a sample with the model's own chat template, thinking off.

    prompt text = template(messages, tools, add_generation_prompt=True, enable_thinking=False)
    full text   = template(messages + [target], ...);  completion = full text minus prompt text,
    without the newline after <|im_end|>. Loss covers the completion tokens only.
    """

    name = "hf_chat_template"

    def __init__(self, tokenizer, enable_thinking: bool = False):
        self.tok = tokenizer
        self.kw = {"enable_thinking": enable_thinking}

    def _texts(self, sample):
        prompt = self.tok.apply_chat_template(
            sample["messages"], tools=sample["tools"], tokenize=False,
            add_generation_prompt=True, **self.kw)
        full = self.tok.apply_chat_template(
            [*sample["messages"], sample["target"]], tools=sample["tools"], tokenize=False,
            add_generation_prompt=False, **self.kw)
        if not full.startswith(prompt):
            raise PrefixMismatch(sample["id"])
        completion = full[len(prompt):]
        if completion.endswith("\n"):
            completion = completion[:-1]
        return prompt, completion

    def encode(self, sample) -> dict:
        prompt, completion = self._texts(sample)
        p = self.tok(prompt, add_special_tokens=False)["input_ids"]
        c = self.tok(completion, add_special_tokens=False)["input_ids"]
        return {"input_ids": p + c, "labels": [IGNORE_INDEX] * len(p) + list(c)}

    def __call__(self, sample) -> int:
        prompt, completion = self._texts(sample)
        return (len(self.tok(prompt, add_special_tokens=False)["input_ids"])
                + len(self.tok(completion, add_special_tokens=False)["input_ids"]))


# ------------------------------------------------------------------ split & hash ---

def id_prefix(rec_id: str) -> str:
    m = _PREFIX_RE.match(rec_id or "")
    return m.group(1) if m else rec_id


def split_by_prefix(records, val_fraction: float, seed: int):
    """Deterministic grouped split -> (train, val, info). Groups (id prefixes) are ordered by
    sha256(seed:prefix); a group joins val when that brings the val share closer to
    `val_fraction`. With few groups the share is coarse -- reported in `info`."""
    groups = defaultdict(list)
    for r in records:
        groups[id_prefix(r["id"])].append(r)
    n = len(records)
    order = sorted(groups, key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
    val_groups, val_n = [], 0
    if len(groups) > 1:
        for g in order:
            size = len(groups[g])
            if not val_groups or abs((val_n + size) / n - val_fraction) < abs(val_n / n - val_fraction):
                val_groups.append(g)
                val_n += size
    val_set = set(val_groups)
    train = [r for g in order if g not in val_set for r in groups[g]]
    val = [r for g in order if g in val_set for r in groups[g]]
    info = {"groups": len(groups), "val_groups": sorted(val_groups), "val_records": len(val),
            "train_records": len(train), "val_fraction_actual": (len(val) / n) if n else None,
            "grouped": len(groups) > 1}
    return train, val, info


def hash_records(records) -> str:
    h = hashlib.sha256()
    for r in sorted(records, key=lambda r: r["id"]):
        h.update(json.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def prefix_check(records) -> dict:
    """Evidence on what an id prefix means: do records sharing it share the market's product
    set (read from the system prompt's situation)?"""
    by = defaultdict(list)
    for r in records:
        by[id_prefix(r["id"])].append(frozenset(_PRODUCT_RE.findall(r["messages"][0].get("content") or "")))
    out = {}
    for p, sets in sorted(by.items()):
        top = Counter(sets).most_common(1)[0][1]
        out[p] = {"records": len(sets), "distinct_product_sets": len(set(sets)),
                  "share_with_most_common_product_set": round(top / len(sets), 4)}
    return out


# ------------------------------------------------------------------ pipeline ---

def preprocess(records, cfg: PreprocessConfig = PreprocessConfig(), token_counter=None,
               manifest=None) -> dict:
    """records (official format) -> {"splits": {role: {"train": [rec], "val": [rec]}}, "stats": dict}.
    Each returned record is cleaned and carries `samples`: [{"turn", "n_tokens"}]."""
    counter = token_counter or approx_sample_tokens
    report = validate_records(records)
    bad = {x["index"] for x in report.invalid}
    valid = [r for i, r in enumerate(records) if i not in bad]
    stats = {"config": asdict(cfg), "token_counter": getattr(counter, "name", "custom"),
             "dataset_manifest": manifest,
             "records_in": len(records), "records_valid": len(valid),
             "records_dropped_invalid": len(bad), "invalid_reason_counts": report.reason_counts,
             "roles": {}}
    if getattr(counter, "name", "") == approx_sample_tokens.name:
        stats["warnings"] = ["token lengths approximate (no tokenizer); max_len filtering is approximate"]
    splits = {}
    for role in ROLES:
        counters, drops = Counter(), Counter()
        cleaned = []
        for rec in (r for r in valid if r["role"] == role):
            c = clean_record(rec, cfg, counters, drops)
            kept = []
            turns = segment_turns(c["messages"])
            for k in c["candidate_turns"]:
                s = build_sample(c, k, cfg.window_turns, turns)
                n = counter(s)
                if n > cfg.max_len:
                    drops["over_max_len"] += 1
                else:
                    kept.append({"turn": k, "n_tokens": n})
            del c["candidate_turns"]
            c["samples"] = kept
            cleaned.append(c)
        train, val, info = split_by_prefix(cleaned, cfg.val_fraction, cfg.seed)
        splits[role] = {"train": train, "val": val}
        toks = lambda rs: [s["n_tokens"] for r in rs for s in r["samples"]]
        stats["roles"][role] = {
            "records": len(cleaned), "assistant_turns": counters["assistant_turns"],
            "samples_kept": len(toks(cleaned)), "samples_dropped": dict(drops),
            "counters": dict(counters),
            "history_window_declared": dict(Counter(str(r["history_window_declared"]) for r in cleaned)),
            "window_turns_shown": dict(sorted(Counter(
                min(cfg.window_turns, s["turn"]) for r in cleaned for s in r["samples"]).items())),
            "tokens_per_sample": {"train": dist(toks(train)), "val": dist(toks(val)),
                                  "all": dist(toks(cleaned))},
            "split": info, "prefix_check": prefix_check(cleaned),
            "data_hash": {"train": hash_records(train), "val": hash_records(val)},
        }
    stats["data_hash"] = hashlib.sha256(json.dumps(
        {"cfg": asdict(cfg), "roles": {r: s["data_hash"] for r, s in stats["roles"].items()},
         "revision": (manifest or {}).get("dataset_revision")}, sort_keys=True).encode()).hexdigest()
    return {"splits": splits, "stats": stats}


def write_outputs(result: dict, out_dir) -> None:
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for role, parts in result["splits"].items():
        for name, recs in parts.items():
            with (out / f"{role}_{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                for r in sorted(recs, key=lambda r: r["id"]):
                    f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    (out / "preprocess_stats.json").write_text(
        json.dumps(result["stats"], indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def load_prepared(path):
    """Read a `<role>_<split>.jsonl` written by write_outputs."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None) -> int:
    import argparse
    from .loading import load_records, read_download_manifest
    ap = argparse.ArgumentParser(prog="marketdata.preprocess")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=PreprocessConfig.max_len)
    ap.add_argument("--window-turns", type=int, default=PreprocessConfig.window_turns)
    ap.add_argument("--no-convert", action="store_true", help="keep tool-call arguments as JSON strings")
    ap.add_argument("--val-fraction", type=float, default=PreprocessConfig.val_fraction)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer", default=None, help="e.g. Qwen/Qwen3.5-4B (exact token counts)")
    ap.add_argument("--tokenizer-revision", default=None)
    ap.add_argument("--max-records", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = PreprocessConfig(a.window_turns, a.max_len, not a.no_convert, a.val_fraction, a.seed)
    counter = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        counter = ChatTemplateTokenizer(AutoTokenizer.from_pretrained(a.tokenizer, revision=a.tokenizer_revision))
    result = preprocess(load_records(a.data, max_records=a.max_records), cfg, counter,
                        read_download_manifest(a.data))
    write_outputs(result, a.out)
    s = result["stats"]
    print(f"data_hash {s['data_hash']}")
    for role, r in s["roles"].items():
        print(f"{role}: records={r['records']} samples={r['samples_kept']} dropped={r['samples_dropped']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
