"""Second follow-up (CPU): cross-tabs that separate confounded findings, and oracle quality-factor sensitivity.

    python -I audit_extra2.py  -> out/audit_extra2.json
"""
from __future__ import annotations
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit as A  # noqa: E402


def rows_for():
    r081, r085 = A.load_r081(), A.load_r085()
    F = {c["id"] + "|" + c["source"]: A.features(c) for c in r081 + r085}
    val = {c["id"]: c for c in r081 if c["source"] == "val"}
    sets = {}
    for adapter in ("L1", "B0"):
        sets[f"R084-{adapter}"] = []
        for g in A.jl(A.REPO / "runs/R084/generations.jsonl"):
            if g["adapter"] == adapter and g["persona"] == "B0" and not g.get("infra"):
                c = val[g["tid"]]
                sets[f"R084-{adapter}"].append((c, F[c["id"] + "|val"], A.action_choice(c, g["tool"], g["args"] or {}),
                                                c["meta"]["agent"]))
    for v in ("L1", "B0"):
        sets[f"R085-{v}"] = [(c, F[c["id"] + "|" + c["source"]],
                              A.action_choice(c, c["meta"]["action_tool"], c["meta"]["action_args"] or {}),
                              f"{c['meta']['run']}/{c['meta']['agent']}") for c in r085 if c["source"] == f"R085-{v}"]
    return sets


def exact(f, ch):
    o = f["oracle"]
    return int((o is None and ch["kind"] == "wait") or (o is not None and ch["kind"] == "buy" and ch.get("pid") == o["product_id"]))


def rate(sel):
    if not sel:
        return {"n": 0}
    ex = [exact(f, ch) for c, f, ch, k in sel]
    return {"n": len(sel), "exact": round(sum(ex) / len(sel), 3), "ci_cluster": A.boot_ci([float(x) for x in ex], [k for *_, k in sel]),
            "regret": round(sum(A.regret_of(c, f, ch) for c, f, ch, k in sel) / len(sel), 3)}


def main():
    sets = rows_for()
    out = {}
    for name, rows in sets.items():
        nq = [r for r in rows if not r[1]["quality_flips_argmax"]]
        d = {}
        # max-utility rule disagreement outside quality flips
        sel = [r for r in nq if ((A.h_maxu_pos(r[1]["cands"], r[0]) or {}).get("product_id", "WAIT")) !=
               (r[1]["oracle"]["product_id"] if r[1]["oracle"] else "WAIT")]
        cnt = Counter()
        for c, f, ch, k in sel:
            h = A.h_maxu_pos(f["cands"], c)
            cp = ch.get("pid") if ch["kind"] == "buy" else ch["kind"]
            cnt["oracle" if f["oracle"] and cp == f["oracle"]["product_id"] else ("max_utility" if h and cp == h["product_id"] else "other")] += 1
        d["max_utility_disagree_no_qflip"] = dict(cnt) | {"n": len(sel)}
        d["unseen_item_target_no_qflip"] = rate([r for r in nq if r[1]["oracle"] and r[1]["oracle"]["product_id"] not in A.EX["values"]])
        d["seen_item_target_no_qflip"] = rate([r for r in nq if r[1]["oracle"] and r[1]["oracle"]["product_id"] in A.EX["values"]])
        d["target_prev_nostock_no_qflip"] = rate([r for r in nq if r[1]["target_prev_nostock"]])
        d["oracle_seller_unseen_in_train(ta_seller_p2_2)"] = rate([r for r in rows if r[1]["oracle"] and r[1]["oracle"].get("seller") == "ta_seller_p2_2"])
        d["oracle_seller_seen"] = rate([r for r in rows if r[1]["oracle"] and r[1]["oracle"].get("seller") not in (None, "ta_seller_p2_2")])
        # seller choice given right product: picked the cheapest listing of that product?
        same_prod = [r for r in rows if r[1]["oracle"] and r[2]["kind"] == "buy" and r[2].get("pid") == r[1]["oracle"]["product_id"]
                     and r[1]["oracle"]["kind"] == "listing"]
        d["right_product_right_seller"] = {"n": len(same_prod), "share": round(sum(r[2].get("seller") == r[1]["oracle"]["seller"] for r in same_prod) / len(same_prod), 3) if same_prod else None}
        # sensitivity to the oracle's quality factor
        sens = {}
        for qv in (A.QV_FACTOR, 0.85, 1.0):
            old = A.QV_FACTOR
            A.QV_FACTOR = qv
            ex, rg = [], []
            for c, f, ch, k in rows:
                f2 = A.features(c)
                ex.append(exact(f2, ch))
                rg.append(A.regret_of(c, f2, ch))
            A.QV_FACTOR = old
            sens[f"qv={qv:.3f}"] = {"exact": round(sum(ex) / len(ex), 3), "regret": round(sum(rg) / len(rg), 3),
                                    "regret_ci_cluster": A.boot_ci(rg, [r[3] for r in rows])}
        d["oracle_quality_factor_sensitivity"] = sens
        out[name] = d
    (A.OUT / "audit_extra2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in out.items():
        print("=====", k)
        for kk, vv in v.items():
            print("  ", kk, json.dumps(vv, ensure_ascii=False))


if __name__ == "__main__":
    main()
