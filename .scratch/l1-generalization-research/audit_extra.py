"""Follow-up checks on audit.py findings (CPU, same data rules as audit.py).

1. Exact-match / regret stratified by decision difficulty (top-2 product margin), R084 val vs R085 E4,
   so that the lower R085 match rate is not just "E4 decisions are harder".
2. Quality-discount cases: cross-tab of the two disagreeing shortcut rules (raw net, max utility) in R085.
3. Realised low-grade share of quality_varies trades in R085 (is the oracle's 0.69 assumption close?).
4. Offer contexts in R084 (L1 fails there?).
5. Training-signal audit: in train, which product IDs carry the quality discount decision.
6. Normalised regret (regret / best_net).

    python -I .scratch/l1-generalization-research/audit_extra.py   -> out/audit_extra.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit as A  # noqa: E402


def main() -> int:
    r081 = A.load_r081()
    r085 = A.load_r085()
    F = {c["id"] + "|" + c["source"]: A.features(c) for c in r081 + r085}
    val = {c["id"]: c for c in r081 if c["source"] == "val"}
    out = {}

    # ---- rows of (ctx, features, choice, regret, exact, clusterkey) per evaluation set
    sets = {}
    gens = A.jl(A.REPO / "runs/R084/generations.jsonl")
    for adapter in ("L1", "B0"):
        rows = []
        for g in gens:
            if g["adapter"] != adapter or g["persona"] != "B0" or g.get("infra"):
                continue
            c = val[g["tid"]]
            f = F[c["id"] + "|val"]
            ch = A.action_choice(c, g["tool"], g["args"] if isinstance(g["args"], dict) else {})
            rows.append((c, f, ch, c["meta"]["agent"]))
        sets[f"R084-{adapter}"] = rows
    for v in ("L1", "B0"):
        rows = []
        for c in r085:
            if c["source"] != f"R085-{v}":
                continue
            f = F[c["id"] + "|" + c["source"]]
            m = c["meta"]
            ch = A.action_choice(c, m["action_tool"], m["action_args"] or {})
            rows.append((c, f, ch, f"{m['run']}/{m['agent']}"))
        sets[f"R085-{v}"] = rows

    def exact(f, ch):
        o = f["oracle"]
        return int((o is None and ch["kind"] == "wait") or
                   (o is not None and ch["kind"] == "buy" and ch.get("pid") == o["product_id"]))

    # 1. margin-stratified ---------------------------------------------------------------------------
    bins = [(0, 1), (1, 3), (3, 8), (8, 1e9)]
    strat = {}
    for name, rows in sets.items():
        s = {}
        for lo, hi in bins:
            sel = [(c, f, ch, k) for c, f, ch, k in rows if f["oracle"] and lo <= f["margin_top2_products"] < hi]
            if not sel:
                continue
            ex = [exact(f, ch) for c, f, ch, k in sel]
            rg = [A.regret_of(c, f, ch) for c, f, ch, k in sel]
            s[f"margin[{lo},{hi if hi < 1e8 else 'inf'})"] = {
                "n": len(sel), "product_exact": round(sum(ex) / len(sel), 3),
                "exact_ci_cluster": A.boot_ci([float(x) for x in ex], [k for *_, k in sel]),
                "mean_regret": round(sum(rg) / len(sel), 3)}
        # also: excluding quality-flip contexts
        sel = [(c, f, ch, k) for c, f, ch, k in rows if not f["quality_flips_argmax"]]
        ex = [exact(f, ch) for c, f, ch, k in sel]
        s["no_quality_flip"] = {"n": len(sel), "product_exact": round(sum(ex) / len(sel), 3),
                                "exact_ci_cluster": A.boot_ci([float(x) for x in ex], [k for *_, k in sel])}
        sel = [(c, f, ch, k) for c, f, ch, k in rows if f["quality_flips_argmax"]]
        ex = [exact(f, ch) for c, f, ch, k in sel]
        s["quality_flip"] = {"n": len(sel), "product_exact": round(sum(ex) / len(sel), 3) if sel else None,
                             "exact_ci_cluster": A.boot_ci([float(x) for x in ex], [k for *_, k in sel])}
        # normalised regret on buy contexts
        nr = [A.regret_of(c, f, ch) / f["best_net"] for c, f, ch, k in rows if f["oracle"] and f["best_net"] > 0]
        s["normalised_regret_mean"] = round(sum(nr) / len(nr), 3)
        s["normalised_regret_ci_cluster"] = A.boot_ci(nr, [k for c, f, ch, k in rows if f["oracle"] and f["best_net"] > 0])
        strat[name] = s
    out["1_margin_stratified"] = strat

    # 2. quality-flip cross-tab in R085-L1 and R084-L1 ----------------------------------------------
    xt = {}
    for name in ("R084-L1", "R085-L1", "R085-B0", "R084-B0"):
        c3 = Counter()
        chosen_varies = Counter()
        for c, f, ch, k in sets[name]:
            if not f["quality_flips_argmax"]:
                continue
            raw = A.h_rawnet(f["cands"], c)
            o = f["oracle"]
            cp = ch.get("pid") if ch["kind"] == "buy" else ch["kind"]
            lab = "oracle" if o and cp == o["product_id"] else ("raw_net_rule" if raw and cp == raw["product_id"]
                                                               else "other")
            c3[lab] += 1
            if ch["kind"] == "buy":
                chosen_varies[str(ch.get("pid") in c["varies"])] += 1
        xt[name] = {"choice": dict(c3), "chosen_item_quality_varies": dict(chosen_varies)}
    out["2_quality_flip_choices"] = xt

    # L1 purchases of quality_varies items: share of all buys, R084 vs R085
    qv = {}
    for name in ("R084-L1", "R085-L1", "R084-B0", "R085-B0"):
        buys = [(c, ch) for c, f, ch, k in sets[name] if ch["kind"] == "buy" and ch.get("pid")]
        n_qv = sum(1 for c, ch in buys if ch["pid"] in c["varies"])
        # oracle would buy a quality_varies item in how many of these contexts
        n_or = sum(1 for c, f, ch, k in sets[name] if f["oracle"] and f["oracle"]["product_id"] in c["varies"])
        qv[name] = {"buys": len(buys), "buys_quality_varies": n_qv,
                    "share": round(n_qv / len(buys), 3) if buys else None,
                    "oracle_target_quality_varies_contexts": n_or, "contexts": len(sets[name])}
    out["2b_quality_varies_purchase_share"] = qv

    # by product id, R085-L1: chosen vs oracle
    by_pid = defaultdict(lambda: Counter())
    for c, f, ch, k in sets["R085-L1"]:
        if ch["kind"] == "buy":
            by_pid[ch["pid"]]["chosen"] += 1
            by_pid[ch["pid"]]["chosen_and_oracle"] += exact(f, ch)
        if f["oracle"]:
            by_pid[f["oracle"]["product_id"]]["oracle"] += 1
    out["2c_R085_L1_by_pid"] = {p: dict(v) | {"varies_E4": p in A.E4["varies"], "in_example": p in A.EX["values"]}
                                for p, v in sorted(by_pid.items())}

    # 3. realised low-grade share in R085 (all buyers), and in train runs for reference ---------------
    def lowgrade(run_dir: Path):
        low = tot = 0
        per = Counter()
        for mdir in sorted(p for p in (run_dir / "markets").iterdir() if p.is_dir()):
            sits = {a["agent"]: a for a in A.jl(mdir / "agents.jsonl")}
            for e in A.jl(mdir / "events.jsonl"):
                if e.get("type") != "turn" or e.get("role") != "buyer":
                    continue
                r = e.get("result")
                if not (isinstance(r, dict) and r.get("ok") and isinstance(r.get("data"), dict)):
                    continue
                g = r["data"].get("grade")
                if g is None:
                    continue
                tot += 1
                low += g == "low"
                per[g] += 1
        return {"trades_with_grade": tot, "low": low, "low_share": round(low / tot, 3) if tot else None}
    out["3_low_grade_share"] = {r: lowgrade(A.REPO / "runs" / r) for r in ("R085a", "R085b", "R011", "R045a")}

    # 4. offer contexts in R084 ------------------------------------------------------------------------
    offers = []
    for name in ("R084-L1", "R084-B0"):
        for c, f, ch, k in sets[name]:
            if not f["has_offers"]:
                continue
            o = f["oracle"]
            offers.append({"set": name, "id": c["id"], "oracle": (o["kind"], o["product_id"], round(o["net"], 2)) if o else "WAIT",
                           "offers": [(x["product_id"], x["price"], x.get("qty", 1)) for x in c["obs"].get("offers_to_you", [])],
                           "chosen": (ch["kind"], ch.get("pid"), ch.get("seller")),
                           "regret": round(A.regret_of(c, f, ch), 2)})
    out["4_offer_contexts"] = offers
    tr = [(c, F[c["id"] + "|train"]) for c in r081 if c["source"] == "train"]
    out["4b_train_offer_labels"] = {
        "contexts_with_offers": sum(1 for c, f in tr if f["has_offers"]),
        "label_accept_offer": sum(1 for c, f in tr if c["meta"]["label_tool"] == "accept_offer"),
        "offer_label_when_offers_present": sum(1 for c, f in tr if f["has_offers"] and c["meta"]["label_tool"] == "accept_offer")}

    # 5. which IDs carry the quality-discount signal in train ----------------------------------------
    sig = Counter()
    for c, f in tr:
        if f["quality_flips_argmax"]:
            raw = A.h_rawnet(f["cands"], c)
            if raw:
                sig[raw["product_id"]] += 1
    out["5_train_quality_flip_raw_choice_ids"] = dict(sig.most_common())
    out["5b_train_quality_varies_ids"] = sorted({p for c, f in tr for p in c["varies"]})

    # 6. herding: R085 L1 same-tick same-listing and resulting no_stock ---------------------------------
    grp = defaultdict(list)
    for c, f, ch, k in sets["R085-L1"]:
        if ch["kind"] == "buy":
            grp[(c["meta"]["run"], c["meta"]["tick"], ch.get("seller"), ch.get("pid"))].append(c)
    sizes = Counter(len(v) for v in grp.values())
    out["6_R085_L1_same_listing_group_sizes"] = dict(sizes)

    # 7. budget: does cash ever bind?  min cash / max target price per set
    out["7_budget"] = {}
    for name in ("train", "val"):
        fs = [F[c["id"] + "|" + name] for c in r081 if c["source"] == name]
        out["7_budget"][name] = {"min_cash": min(f["cash"] for f in fs),
                                 "contexts_where_any_positive_listing_unaffordable": sum(f["budget_binding"] for f in fs)}
    for v in ("L1", "B0"):
        fs = [F[c["id"] + "|" + c["source"]] for c in r085 if c["source"] == f"R085-{v}"]
        out["7_budget"][f"R085-{v}"] = {"min_cash": min(f["cash"] for f in fs),
                                        "contexts_where_any_positive_listing_unaffordable": sum(f["budget_binding"] for f in fs)}

    (A.OUT / "audit_extra.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("wrote", A.OUT / "audit_extra.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
