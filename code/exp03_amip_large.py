# exp03: same as exp02 with larger schedules (5-30 games per pair, n 6-12, budget 80)
"""Search for instances where the first-order (influence/AMIP-style) flip count overstates the exact
minimum number of result flips needed to break top-k (a 'false stable' for the first-order rule).

first-order m_inf(i,j): smallest m such that sum of the m most negative linear effects on th_i - th_j <= -gap
exact upper bound m_ex: greedy with exact refit (at each step pick the flip that most decreases the exact
min-margin over pairs), confirmed by refit; MLE must exist after every step (otherwise the step is skipped).
Usage: exp02_amip_search.py SEED NINST
"""
import json, sys
import numpy as np
from bt import mle_exists, fit, laplacian, resist, topk, margin

seed = int(sys.argv[1]); ninst = int(sys.argv[2])
rng = np.random.default_rng(seed)


def rand_instance(n, p_edge, maxg, spread):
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
        if mle_exists(Wm):
            return N, Wm


def first_order_m(N, Wm, S, mmax):
    n = N.shape[0]
    th = fit(N, Wm.sum(1)); _, Lp = resist(laplacian(N, th))
    T = [j for j in range(n) if j not in S]
    best = None
    for i in S:
        for j in T:
            v = Lp[i] - Lp[j]
            effs = sorted(v[b] - v[a] for a in range(n) for b in range(n) for _ in range(Wm[a, b]))
            acc = th[i] - th[j]
            for m, e in enumerate(effs[:mmax], 1):
                acc += e
                if acc <= 0:
                    best = m if best is None else min(best, m)
                    break
    return best


def greedy_exact(N, Wm, S, mmax):
    Wc = Wm.copy(); n = N.shape[0]
    for m in range(1, mmax + 1):
        best = None
        for a in range(n):
            for b in range(n):
                if Wc[a, b] == 0:
                    continue
                W2 = Wc.copy(); W2[a, b] -= 1; W2[b, a] += 1
                if not mle_exists(W2):
                    continue
                mg = margin(fit(N, W2.sum(1)), S)
                if best is None or mg < best[0]:
                    best = (mg, a, b)
        if best is None:
            return None, None
        mg, a, b = best
        Wc[a, b] -= 1; Wc[b, a] += 1
        if mg <= 0:
            return m, (Wm - Wc).tolist()
    return None, None


rows = []
for it in range(ninst):
    n = int(rng.integers(6, 13))
    N, Wm = rand_instance(n, p_edge=float(rng.uniform(0.3, 1.0)), maxg=int(rng.integers(5, 31)),
                         spread=float(rng.uniform(0.5, 2.5)))
    th = fit(N, Wm.sum(1))
    k = int(rng.integers(1, min(4, n - 1) + 1))
    S = topk(th, k)
    mmax = 80
    mi = first_order_m(N, Wm, S, mmax)
    me, wit = greedy_exact(N, Wm, S, mmax)
    r = {"n": n, "k": k, "games": int(N.sum() // 2), "m_first_order": mi, "m_exact_greedy": me}
    if me is not None and (mi is None or me < mi):
        r["N"] = N.tolist(); r["Wm"] = Wm.tolist(); r["S"] = sorted(S); r["flips_matrix"] = wit
    rows.append(r)
summ = {"n": len(rows),
        "false_stable_first_order": sum(1 for r in rows if r["m_exact_greedy"] is not None and (r["m_first_order"] is None or r["m_exact_greedy"] < r["m_first_order"])),
        "first_order_too_optimistic_attack": sum(1 for r in rows if r["m_first_order"] is not None and (r["m_exact_greedy"] is None or r["m_first_order"] < r["m_exact_greedy"])),
        "equal": sum(1 for r in rows if r["m_first_order"] == r["m_exact_greedy"])}
print(json.dumps(summ))
json.dump({"summary": summ, "rows": rows}, open(f"exp03_out_{seed}.json", "w"))
