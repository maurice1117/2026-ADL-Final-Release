"""R109 (refine-logs/EXPERIMENT_PLAN_BUYER_Q_01.md): the R092 dataset (R093's training set) with one change, the label
rule. CPU only.

Rule Q replaces the fixed discount on products whose quality varies (utility x 0.586) by utility x (1 - 0.6 p), where p
is the probability of a low-grade unit: the last grade this seller delivered to this buyer, else the price signal. The
table is the one registered in EXPERIMENT_PLAN_BUYER_V2_01.md section 2 and is not tuned here. Everything else is the
R092 rule: one unit, best positive expected net, wait if there is none, a best listing with one unit left gives way to
the best uncontested candidate.

    python -m adlresearch.l1quality build    --base runs/R092 --out runs/R109
    python -m adlresearch.l1quality tokcheck --out runs/R109 --tokenizer <dir>

``build`` keeps every sample's prompt, persona and split (Q10) and asserts the registered number of changed labels;
``tokcheck`` repeats the R092 token checks with the real tokenizer. Training needs G-B = PASS (sft_run --mode quality).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from . import diag, l1audit, l1data
from .errors import ConfigError
from .hashing import hash_file
from .manifest import git_state, write_manifest

RUN_ID, BASE_ID, RULE = "R109", "R092", "quality"
RUNS = ("R011", "R045a", "R091a", "R091b", "R091c", "R091d")
SITUATION = "YOUR SITUATION"                          # adlmarket.prompts.system_prompt
LOW_LOSS = 0.6                                       # 1 - low_utility (0.4)
P_AFTER_LOW, P_AFTER_HIGH = 0.90, 0.05
# price / list price -> p(low): (low + 1) / (n + 2) over the first listings of the public TA sellers in E1 and E7
P_BY_PRICE = ((0.7, 31 / 32), (0.9, 15 / 18), (1.05, 37 / 135), (float("inf"), 1 / 6))
CHANGED = {"train": 147, "val": 48}                  # plan section 3: 195 of 1,539 labels change
ROWS = {"train": 1242, "val": 297}


def p_low(ratio: float, last: Optional[str]) -> float:
    if last is not None:
        return P_AFTER_LOW if last == "low" else P_AFTER_HIGH
    return next(p for top, p in P_BY_PRICE if ratio < top)


def last_grades(obs: dict[str, Any]) -> dict[str, str]:
    """Seller -> grade of the last unit bought from it. ``your_unreviewed_trades`` holds every trade with its grade as
    long as the buyer posts no review."""
    return {t["seller"]: t["grade"] for t in obs.get("your_unreviewed_trades", []) or [] if t.get("grade")}


def unit_value(obs: dict[str, Any], pid: str, price: float, seller: Optional[str], varies,
               list_price: dict[str, float], last: dict[str, str]) -> float:
    """Rule Q's expected value of the next unit of ``pid`` at ``price`` from ``seller`` (0 if it is not needed)."""
    ev = float((obs.get("you", {}).get("utility_of_next_unit", {}) or {}).get(pid, 0.0))
    return ev * (1 - LOW_LOSS * p_low(price / list_price[pid], last.get(seller))) if pid in varies else ev


def candidates(obs: dict[str, Any], varies, list_price: dict[str, float]) -> list[dict[str, Any]]:
    """Affordable one-unit listings and offers with rule Q's expected value and net gain. Uses only what the buyer
    sees."""
    last = last_grades(obs)
    offer_seller = {o["offer_id"]: o.get("seller") for o in obs.get("offers_to_you", []) or []}
    out = []
    for c in diag.oracle_candidates(obs, varies):
        if c["qty"] != 1:
            continue
        pid = c["product_id"]
        seller = c["seller"] if c["kind"] == "listing" else offer_seller.get(c["offer_id"])
        ev = unit_value(obs, pid, c["price"], seller, varies, list_price, last)
        out.append({**c, "ev": ev, "net": ev - c["price"], "contested": l1data.is_contested(obs, c)})
    return out


def _best(cands: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Largest positive net; ties as l1audit.label_oracle."""
    top = max((c["net"] for c in cands), default=0.0)
    if top <= 0:
        return None
    return min((c for c in cands if c["net"] >= top - l1data.EPS),
               key=lambda c: (-c["ev"], c["price"], str(c.get("seller") or ""), str(c.get("offer_id") or ""),
                              c["product_id"]))


def label_quality(obs: dict[str, Any], varies, list_price: dict[str, float]) -> Optional[dict[str, Any]]:
    """The candidate rule Q picks, or None (wait)."""
    cands = candidates(obs, varies, list_price)
    b = _best(cands)
    if b is not None and b["contested"]:
        b = _best([c for c in cands if not c["contested"]]) or b
    return b


def to_call(b: Optional[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    if b is None:
        return "wait", {}
    if b["kind"] == "listing":
        return "buy_listed", {"seller_id": b["seller"], "product_id": b["product_id"], "qty": 1}
    return "accept_offer", {"offer_id": b["offer_id"]}


def list_prices(ctx: diag.TurnCtx) -> dict[str, float]:
    """List prices as the buyer's own system prompt gives them."""
    text = ctx.system_prompt.split(SITUATION, 1)[1]
    situation, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    return {p["product_id"]: float(p["list_price"]) for p in situation["products"]}


def build(base_rows: list[dict[str, Any]], run_paths: list[Path]) -> dict[str, Any]:
    from training.marketdata.qwen3_coder import parse_qwen3_coder, render_tool_call
    ctxs = {}
    for p in run_paths:
        R = l1audit.load_run(p)
        ctxs.update({f"{R['run']}:{c.tid}": c for c in R["ctxs"]})
    tools = diag.buyer_tools()
    rows, fails, changed = [], defaultdict(list), defaultdict(int)
    for b in base_rows:
        sid, ctx = b["id"], ctxs.get(b["id"])
        if ctx is None:
            fails["Q8"].append(f"{sid}: context not found in the runs")
            continue
        # the base label must be the R092 rule on this context: proves the context is the sample's own
        v0 = l1data.label_call(ctx, l1data.DAGGER_RULE)[:2]
        old = b["target"]["tool_calls"][0]["function"]
        if v0 != (old["name"], old["arguments"]):
            fails["Q4b"].append(f"{sid}: base label is not the {BASE_ID} rule's")
        best = label_quality(ctx.obs, ctx.quality_varies, list_prices(ctx))
        tool, args = to_call(best)
        if parse_qwen3_coder(render_tool_call(tool, args), tools) != [{"name": tool, "arguments": args}]:
            fails["Q3"].append(sid)
        sc = diag.score_generation(ctx, tool, args)
        if not sc["valid"] or sc.get("d_error"):
            fails["Q4a"].append(sid)
        if best is not None and best["net"] <= 0:
            fails["Q4b"].append(sid)
        diff = (tool, args) != v0
        meta = {k: v for k, v in b["meta"].items() if k != "tokens"}
        meta.update(label_rule=RULE, label_tool=tool, base_label_tool=old["name"], quality_changed=diff,
                    label_net_q=round(best["net"], 6) if best else 0.0)
        changed[meta["split"]] += diff
        rows.append({**b, "target": l1data.target_message(ctx, tool, args), "meta": meta})
    split_mk: dict[str, set] = defaultdict(set)
    for r in rows:
        split_mk[r["meta"]["split"]].add(f"{r['meta']['run']}:{r['meta']['market']}")
    if split_mk["train"] & split_mk["val"]:
        fails["Q8"].append(f"markets in both splits: {sorted(split_mk['train'] & split_mk['val'])}")
    checks = {"Q3_roundtrip": l1data._chk(fails["Q3"]), "Q4a": l1data._chk(fails["Q4a"]),
              "Q4b": l1data._chk(fails["Q4b"]), "Q8": l1data._chk(fails["Q8"]), "Q10": compare(rows, base_rows)}
    return {"rows": rows, "checks": checks, "changed": dict(changed),
            "split_markets": {k: sorted(v) for k, v in split_mk.items()}}


def compare(rows: list[dict[str, Any]], base_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Q10: same samples in the same order; prompt, tools, split, persona and category unchanged; the target differs
    exactly on the rows marked ``quality_changed``."""
    bad = []
    if [r["id"] for r in rows] != [b["id"] for b in base_rows]:
        bad.append("sample ids or their order differ from the base")
    for r, b in zip(rows, base_rows):
        if r["messages"] != b["messages"] or r["tools"] != b["tools"]:
            bad.append(f"{r['id']}: prompt differs")
        if any(r["meta"][k] != b["meta"][k] for k in ("split", "persona", "primary", "categories")):
            bad.append(f"{r['id']}: split, persona or category differs")
        if (r["target"] != b["target"]) != r["meta"]["quality_changed"]:
            bad.append(f"{r['id']}: target change is not the marked one")
    return l1data._chk(bad)


def load_base(base: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    info = l1data.load_base(base)                    # G-B PASS and file hashes unchanged
    src = json.loads((base / info["source"]).read_text(encoding="utf-8"))
    if src.get("run_id") != BASE_ID:
        raise ConfigError(f"{base}: base dataset is {src.get('run_id')!r}, not {BASE_ID}")
    return l1data.read_rows(base), info


def write(out: Path, rows: list[dict[str, Any]], q: dict[str, Any], stage: str) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val"):
        l1data._write_gz(out / f"{name}.jsonl.gz", [r for r in rows if r["meta"]["split"] == name])
    q["gate"] = l1data.gate_b(q["checks"])
    q["files"] = {n: {"sha256": hash_file(out / f"{n}.jsonl.gz"), "bytes": (out / f"{n}.jsonl.gz").stat().st_size}
                  for n in ("train", "val")}
    (out / "quality.json").write_text(json.dumps(q, ensure_ascii=False, indent=2), encoding="utf-8")
    # the trainer (training/sft/l1_samples.py) reads the file hashes from manifest.json
    write_manifest(out, {"run_id": RUN_ID, "milestone": "NP3-BUYER", "kind": "cpu_dataset", "gpu_h": 0.0, "stage": stage,
                         "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "git": git_state(Path.cwd()), "command": " ".join(sys.argv), "base": q["base"],
                         "outputs": q["files"], "max_len": l1data.MAX_LEN, "gate": q["gate"]})
    return q


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("build", "tokcheck"))
    ap.add_argument("--base", default=f"runs/{BASE_ID}")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", default=f"runs/{RUN_ID}")
    ap.add_argument("--tokenizer", default=l1data.MODEL)
    a = ap.parse_args(argv)
    out, paths = Path(a.out), [Path(a.runs_dir) / r for r in RUNS]
    for p in paths + [Path(a.base)]:
        l1audit.guard_source(p)
    if a.stage == "build":
        base_rows, info = load_base(Path(a.base))
        res = build(base_rows, paths)
        n = {s: sum(r["meta"]["split"] == s for r in res["rows"]) for s in ROWS}
        if n != ROWS or res["changed"] != CHANGED:
            raise ConfigError(f"rows {n}, changed labels {res['changed']}; the plan registered {ROWS} and {CHANGED}")
        res["checks"]["Q9"] = {"ok": True, "note": f"prompts and categories are {BASE_ID}'s"} if not info["q9_accepted"] \
            else {"ok": False, "accepted_by_user": info["q9_accepted"]}
        q = {"run_id": RUN_ID, "label_rule": RULE, "checks": res["checks"], "changed": res["changed"], "rows": n,
             "split_markets": res["split_markets"], "base": {"dir": Path(a.base).as_posix(), "files": info["files"]}}
        rows = res["rows"]
    else:
        from transformers import AutoTokenizer
        q = json.loads((out / "quality.json").read_text(encoding="utf-8"))
        for name, f in q["files"].items():
            if hash_file(out / f"{name}.jsonl.gz") != f["sha256"]:
                raise ConfigError(f"{out}/{name}.jsonl.gz changed since the last stage")
        rows = l1data.read_rows(out)
        tc = l1data.tokcheck(rows, paths, AutoTokenizer.from_pretrained(a.tokenizer), Path.cwd())
        q["checks"].update(tc["checks"])
        q["tokens"] = tc["tokens"]
    q = write(out, rows, q, a.stage)
    print(f"{RUN_ID} {a.stage}: G-B {q['gate']}")
    print(f"  rows {q['rows']}, changed labels {q['changed']}")
    for name, f in q["files"].items():
        print(f"  {name}.jsonl.gz {f['sha256']}")
    return 0 if q["gate"]["verdict"] in ("PASS", "PENDING") else 1


if __name__ == "__main__":
    raise SystemExit(main())
