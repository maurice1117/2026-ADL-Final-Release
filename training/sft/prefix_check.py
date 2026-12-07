"""Smoke step 1: does the real Qwen3.5 chat template render `prompt + target` as an extension
of the generation prompt?  (Ticket 07, open question 2.)  Stops at the first mismatch and prints
the difference.

    python -m sft.prefix_check --prepared-dir <dir> --tokenizer <model dir | Qwen/Qwen3.5-4B> [-n 50]

`--prepared-dir` may come from a preprocess run without a tokenizer (approximate lengths): only
the messages are used here.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

from marketdata.preprocess import ChatTemplateTokenizer, PrefixMismatch, iter_samples, load_prepared


def first_diff(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def gather_samples(prepared_dir, n: int, window_turns: int = 6):
    """n samples spread over the records (several turns each, both roles when present)."""
    recs = []
    for f in sorted(glob.glob(str(Path(prepared_dir) / "*_train.jsonl"))):
        recs.append(load_prepared(f))
    out = []
    pools = [[s for r in rs for s in iter_samples(r, window_turns)] for rs in recs]
    i = 0
    while len(out) < n and any(pools):
        for p in pools:
            if p:
                out.append(p.pop(0 if i % 3 else len(p) // 2))
        i += 1
    return out[:n]


def check_samples(tok, samples) -> dict:
    """Run ChatTemplateTokenizer over samples; returns {'checked', 'mismatches':[{id, at, prompt_tail,
    full_around}], 'n_label_tokens': [...]}.  Never raises PrefixMismatch."""
    enc = ChatTemplateTokenizer(tok)
    bad, label_counts = [], []
    for s in samples:
        try:
            e = enc.encode(s)
            label_counts.append(sum(1 for x in e["labels"] if x != -100))
        except PrefixMismatch:
            kw = enc.kw
            prompt = tok.apply_chat_template(s["messages"], tools=s["tools"], tokenize=False,
                                             add_generation_prompt=True, **kw)
            full = tok.apply_chat_template([*s["messages"], s["target"]], tools=s["tools"], tokenize=False,
                                           add_generation_prompt=False, **kw)
            at = first_diff(prompt, full)
            bad.append({"id": s["id"], "diff_at": at, "prompt_len": len(prompt),
                        "prompt_around": prompt[max(0, at - 120):at + 120],
                        "full_around": full[max(0, at - 120):at + 120]})
    return {"checked": len(samples), "mismatches": bad, "label_tokens_min": min(label_counts, default=0)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sft.prefix_check")
    ap.add_argument("--prepared-dir", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("-n", type=int, default=50)
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, revision=a.revision)
    samples = gather_samples(a.prepared_dir, a.n)
    if not samples:
        print("no samples found", file=sys.stderr)
        return 2
    res = check_samples(tok, samples)
    print(f"checked {res['checked']} samples; min label tokens {res['label_tokens_min']}")
    if res["mismatches"]:
        for m in res["mismatches"][:3]:
            print(f"\nPrefixMismatch {m['id']} at char {m['diff_at']} (prompt len {m['prompt_len']})")
            print("--- prompt render:\n" + m["prompt_around"])
            print("--- full render:\n" + m["full_around"])
        print(f"\nSTOP: {len(res['mismatches'])} PrefixMismatch(es); fix ChatTemplateTokenizer before training.",
              file=sys.stderr)
        return 1
    print("OK: no PrefixMismatch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
