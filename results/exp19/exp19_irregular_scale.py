"""exp19 (BT-19, scale): irregular schedules with many games, where radii are large and T3a does not apply.
n players, each pair present with prob 0.6 (connected comparison graph required), N_ij ~ U{5..40},
true strengths N(0, 0.6^2); top-k with k ~ U{1..3}. T2b-all/edges, T4, T4+R, greedy attack; every STABLE
claim and every witness re-checked by rigorous.py. Usage: SEED NINST LAM N"""
import json, sys
import numpy as np
from scipy.sparse.csgraph import connected_components
from bt import mle_exists, fit, topk
from audit_common import audit

seed, ninst, LAM, n = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
rng = np.random.default_rng(seed)
out = open(f"exp19_out_{seed}_{n}_lam{LAM}.jsonl", "w")
it = 0
while it < ninst:
    N = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.6:
                N[i, j] = N[j, i] = rng.integers(5, 41)
    if connected_components(N > 0, directed=False)[0] != 1:
        continue
    th = rng.normal(0, 0.6, n)
    Wm = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            w = rng.binomial(N[i, j], 1 / (1 + np.exp(th[j] - th[i])))
            Wm[i, j], Wm[j, i] = w, N[i, j] - w
    if LAM == 0 and not mle_exists(Wm):
        continue
    k = int(rng.integers(1, 4))
    S = topk(fit(N, Wm.sum(1), lam=LAM), k)
    rec = audit(N, Wm, S, LAM, 1.0, mmax=80, do_down=False)
    rec.update({"seed": seed, "idx": it, "k": k, "N": N.tolist(), "Wm": Wm.tolist()})
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(it, n, k, {kk: (rec[kk]["m"], rec[kk].get("rig")) for kk in ("t2b_all", "t2b_edges", "t4", "t4_look1", "attack")}, flush=True)
    it += 1
