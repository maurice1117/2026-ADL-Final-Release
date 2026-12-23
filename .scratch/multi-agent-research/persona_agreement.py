"""CPU-only: does changing the persona change L1's action? (R084 offline generations, already on disk.)

runs/R084/generations.jsonl holds, for the same context (tid) and the same sampling seed index k, generations by
adapter {B0, L1} x persona {B0, P-AB, P-AB'} (compat contexts: P-AB and P-AB' only; probe contexts overlap).
Compares:
  cross-persona agreement : same adapter, same context, same k (same seed), persona differs
  within-persona agreement: same adapter, same persona, same context, different k (different seed)
If cross ~= within, the persona moves the action no more than resampling does.
Action identity = (tool, arguments) exactly as generated. Context-cluster bootstrap 95% CI.

    py .scratch/multi-agent-research/persona_agreement.py
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"


def ci(per_ctx: dict[str, tuple[int, int]], n: int = 2000) -> tuple[float, float, float]:
    keys = list(per_ctx)
    tot = sum(a for a, _ in per_ctx.values()) / max(1, sum(b for _, b in per_ctx.values()))
    rng = random.Random(0)
    vals = []
    for _ in range(n):
        s = [per_ctx[rng.choice(keys)] for _ in keys]
        d = sum(b for _, b in s)
        vals.append(sum(a for a, _ in s) / d if d else 0)
    vals.sort()
    return tot, vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def main() -> None:
    rows = [json.loads(line) for line in (ROOT / "runs/R084/generations.jsonl").open(encoding="utf-8")]
    act = {(r["adapter"], r["persona"], r["tid"], r["k"]): (r["tool"], r["args"]) for r in rows}
    L = ["# Persona sensitivity of L1 vs B0 (R084 generations, offline)", "",
         "| adapter | comparison | units (pairs) | contexts | agreement | 95% CI (context bootstrap) |", "|---|---|---|---|---|---|"]
    res = {}
    for ad in ("L1", "B0"):
        for pa, pb in (("P-AB", "P-AB′"), ("B0", "P-AB"), ("B0", "P-AB′")):
            per = defaultdict(lambda: [0, 0])
            for (a, p, tid, k), v in act.items():
                if a != ad or p != pa:
                    continue
                w = act.get((ad, pb, tid, k))
                if w is None:
                    continue
                per[tid][0] += v == w
                per[tid][1] += 1
            if per:
                t, lo, hi = ci({k: tuple(v) for k, v in per.items()})
                n = sum(v[1] for v in per.values())
                L.append(f"| {ad} | cross: {pa} vs {pb} (same seed) | {n} | {len(per)} | {t:.3f} | [{lo:.3f}, {hi:.3f}] |")
                res[f"{ad}|cross|{pa}|{pb}"] = [t, lo, hi, n]
        for p in ("B0", "P-AB", "P-AB′"):
            per = defaultdict(lambda: [0, 0])
            byctx = defaultdict(list)
            for (a, pp, tid, k), v in act.items():
                if a == ad and pp == p:
                    byctx[tid].append(v)
            for tid, vs in byctx.items():
                for i in range(len(vs)):
                    for j in range(i + 1, len(vs)):
                        per[tid][0] += vs[i] == vs[j]
                        per[tid][1] += 1
            per = {k: v for k, v in per.items() if v[1]}
            if per:
                t, lo, hi = ci({k: tuple(v) for k, v in per.items()})
                n = sum(v[1] for v in per.values())
                L.append(f"| {ad} | within {p} (different seed) | {n} | {len(per)} | {t:.3f} | [{lo:.3f}, {hi:.3f}] |")
                res[f"{ad}|within|{p}"] = [t, lo, hi, n]
    OUT.mkdir(exist_ok=True)
    (OUT / "persona_agreement.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "persona_agreement.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
