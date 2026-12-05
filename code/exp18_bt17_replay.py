"""exp18 (BT-17 + BT-18): replay the exact BT-14 instances of exp15v2 (same seeds, same RNG consumption) and
re-check every STABLE output (T2b-all, T2b-edges, T4, T4+R) and every greedy UNSTABLE witness with the
independent rigorous verifier rigorous.py (Arb ball arithmetic, no fixed tolerance). For ridge also BT-18
(downward iteration from the explicit supersolution 2m/lam). Usage: SEED NINST LAM"""
import json, sys
import numpy as np
from bt import mle_exists, fit, topk
from audit_common import audit

seed = int(sys.argv[1]); ninst = int(sys.argv[2]); LAM = float(sys.argv[3])
rng = np.random.default_rng(seed)
ref = json.load(open(f"exp15v2_out_{seed}_lam{LAM}.json"))["rows"]


def rand_instance(n, p_edge, maxg, spread):          # identical to exp15_bt14.py
    while True:
        N = np.zeros((n, n), int)
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < p_edge:
                    N[i, j] = N[j, i] = rng.integers(1, maxg + 1)
        th = rng.normal(0, spread, n)
        Wm = np.zeros((n, n), int)
        for i in range(n):
            for j in range(i + 1, n):
                w = rng.binomial(N[i, j], 1 / (1 + np.exp(th[j] - th[i])))
                Wm[i, j], Wm[j, i] = w, N[i, j] - w
        if LAM > 0 or mle_exists(Wm):
            return N, Wm


out = open(f"exp18_out_{seed}_lam{LAM}.jsonl", "w")
for it in range(ninst):
    n = int(rng.integers(5, 11))
    N, Wm = rand_instance(n, p_edge=float(rng.uniform(0.4, 1.0)), maxg=int(rng.integers(3, 21)),
                         spread=float(rng.uniform(0.5, 2.0)))
    th = fit(N, Wm.sum(1), lam=LAM)
    k = int(rng.integers(1, min(4, n - 1) + 1))
    S = topk(th, k)
    r0 = ref[it]
    assert (r0["n"], r0["k"], r0["games"]) == (n, k, int(N.sum() // 2)), "replay mismatch"
    rec = audit(N, Wm, S, LAM, 1.0, mmax=40)
    rec.update({"seed": seed, "idx": it, "k": k, "N": N.tolist(), "Wm": Wm.tolist(),
                "ref": {key: r0[key] for key in ("m_lb_cert", "m_lb_look1", "m_lb_t2b_all", "m_lb_t2b_edges", "m_exact_greedy")}})
    rec["match_ref"] = {"t4": rec["t4"]["m"] + 1 == r0["m_lb_cert"], "look1": rec["t4_look1"]["m"] + 1 == r0["m_lb_look1"],
                        "t2b_all": rec["t2b_all"]["m"] + 1 == r0["m_lb_t2b_all"], "t2b_edges": rec["t2b_edges"]["m"] + 1 == r0["m_lb_t2b_edges"],
                        "attack": rec["attack"]["m"] == r0["m_exact_greedy"]}
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(it, n, k, {kk: (rec[kk]["m"], rec[kk].get("rig")) for kk in ("t2b_all", "t2b_edges", "t4", "t4_look1", "attack")},
          rec.get("t4_down", {}).get("m"), rec["match_ref"], flush=True)
