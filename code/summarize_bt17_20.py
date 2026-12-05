"""Summaries of exp18 (BT-17/18 replay of BT-14), exp19 (irregular, scale), app04 (sports, irregular) and
exp20 (half-point model) -> results/summary_bt17_20.json. 'decided' = rigorously verified certificate m with
m + 1 = size of a rigorously verified attack witness (so kappa_rank is determined exactly)."""
import glob, json, os
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
M = ("t2b_all", "t2b_edges", "t4", "t4_look1")


def block(rs):
    att = [r for r in rs if r["attack"]["m"] is not None and r["attack"].get("rig")]
    nt = [r for r in att if r["attack"]["m"] > 1]
    o = {"instances": len(rs), "witness_verified": len(att), "witness_unverified": sum(1 for r in rs if r["attack"]["m"] is not None and not r["attack"].get("rig")),
         "nontrivial": len(nt), "sum_attack": sum(r["attack"]["m"] for r in att)}
    for k in M:
        claims = [r for r in rs if r[k]["m"] >= 1]
        o[k] = {"claims": len(claims), "rig_verified": sum(1 for r in claims if r[k]["rig"]),
                "sum_certified": sum(r[k]["m"] for r in rs if r[k]["rig"]),
                "decided": sum(1 for r in att if r[k]["rig"] and r[k]["m"] + 1 == r["attack"]["m"]),
                "decided_nontrivial": sum(1 for r in nt if r[k]["rig"] and r[k]["m"] + 1 == r["attack"]["m"]),
                "cpu_total_s": round(sum(r[k]["cpu"] for r in rs), 2)}
    o["look_gt_t4"] = sum(1 for r in rs if r["t4_look1"]["m"] > r["t4"]["m"])
    o["look_gt_t4_and_decided"] = sum(1 for r in att if r["t4_look1"]["m"] > r["t4"]["m"] and r["t4_look1"]["m"] + 1 == r["attack"]["m"])
    o["center_delta_max"] = max(r["center_delta"] for r in rs if r["center_ok"])
    return o


out = {}
R = [json.loads(l) for f in sorted(glob.glob(f"{B}/exp18/*.jsonl")) for l in open(f)]
out["bt14_replay"] = {str(lam): block([r for r in R if r["lam"] == lam]) for lam in (0.0, 0.5)}
out["bt14_replay"]["mismatch_vs_exp15v2"] = sum(1 for r in R for v in r["match_ref"].values() if not v)
rr = [r for r in R if r["lam"] == 0.5]
out["bt18"] = {"instances": len(rr), "explicit_supersolution_verified": sum(1 for r in rr if r["t4_down"].get("explicit_supersolution_rig", r["t4_down"]["m"] == 0)),
               "down_claims": sum(1 for r in rr if r["t4_down"]["m"] >= 1), "down_rig": sum(1 for r in rr if r["t4_down"]["m"] >= 1 and r["t4_down"]["rig"]),
               "down_m_eq_up_m": sum(1 for r in rr if r["t4_down"]["m"] == r["t4"]["m"]),
               "down_iters_max": max(r["t4_down"].get("iters", 0) for r in rr),
               "sum_down": sum(r["t4_down"]["m"] for r in rr), "sum_up": sum(r["t4"]["m"] for r in rr),
               "down_lt_up": [[r["seed"], r["idx"], r["t4_down"]["m"], r["t4"]["m"]] for r in rr if r["t4_down"]["m"] < r["t4"]["m"]]}
R = [json.loads(l) for f in sorted(glob.glob(f"{B}/exp19/*.jsonl")) for l in open(f)]
out["irregular_scale"] = {f"n{n}_lam{lam}": block([r for r in R if r["lam"] == lam and r["n"] == n]) for n in (8, 12) for lam in (0.0, 0.5)}
A = [json.load(open(f)) for f in sorted(glob.glob(f"{B}/app04/*.json"))]
A = [a for a in A if "skip" not in a]
out["sports"] = {"rows": [{"dataset": a["dataset"], "G": a["G"], "lam": a["lam"], "k": a["k"], **{k: a[k]["m"] for k in M}, **{k + "_rig": a[k]["rig"] for k in M},
                           "attack": a["attack"]["m"], "attack_rig": a["attack"].get("rig"), "attack_float_margin": a["attack"]["float_margin"]} for a in A]}
out["sports"]["summary"] = {d: block([a for a in A if a["dataset"] == d]) for d in ("mlb", "epl")}
if os.path.exists(f"{B}/exp20_out.json"):
    e = json.load(open(f"{B}/exp20_out.json"))
    out["halfpoint"] = {"radii": [{"k": r["k"], "kappa_le": r["le"]["kappa"], "kappa_lt": r["lt"]["kappa"],
                                   "strict_reversed_rig": [r["lt"]["bt_rigorous_reversed_lam0.0"][0], r["lt"]["bt_rigorous_reversed_lam0.5"][0]]} for r in e["rows"]],
                        "certificates": [{"lam": c["lam"], "k": c["k"], **{k: [c[k]["m"], c[k]["rig"]] for k in M}} for c in e["certificates"]]}
json.dump(out, open(f"{B}/summary_bt17_20.json", "w"), indent=1)
print(json.dumps(out, indent=1)[:6000])
