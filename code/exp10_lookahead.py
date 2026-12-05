"""exp10 (cert2 + lookahead depth 1, ridge LAM): certified lower bound (cert.py: box invariance + Rayleigh + max principle + Cauchy-Schwarz)
vs first-order count vs greedy exact attack (upper bound on the exact minimum). Usage: SEED NINST"""
import json, sys
import numpy as np
from bt import mle_exists, fit, laplacian, resist, topk, margin
from cert2 import certified_m, certified_m_lookahead
seed = int(sys.argv[1]); ninst = int(sys.argv[2]); LAM = float(sys.argv[3])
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
        if LAM > 0 or mle_exists(Wm):
            return N, Wm


def first_order_m(N, Wm, S, mmax):
    n = N.shape[0]
    th = fit(N, Wm.sum(1), lam=LAM); _, Lp = resist(laplacian(N, th), LAM)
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
                if LAM == 0 and not mle_exists(W2):
                    continue
                mg = margin(fit(N, W2.sum(1), lam=LAM), S)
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
    n = int(rng.integers(5, 11))
    N, Wm = rand_instance(n, p_edge=float(rng.uniform(0.4, 1.0)), maxg=int(rng.integers(3, 21)),
                         spread=float(rng.uniform(0.5, 2.0)))
    th = fit(N, Wm.sum(1), lam=LAM)
    k = int(rng.integers(1, min(4, n - 1) + 1))
    S = topk(th, k)
    mmax = 40
    mlb = certified_m(N, Wm, S, mmax=mmax, lam=LAM) + 1; why = "cert2"
    mlb1 = certified_m_lookahead(N, Wm, S, mmax=mmax, lam=LAM, depth=1) + 1
    mi = first_order_m(N, Wm, S, mmax)
    me, wit = greedy_exact(N, Wm, S, mmax)
    rows.append({"n": n, "k": k, "games": int(N.sum() // 2), "m_lb_cert": mlb, "m_lb_look1": mlb1, "lb_reason": why,
                 "m_first_order": mi, "m_exact_greedy": me})
    assert me is None or (mlb <= me and mlb1 <= me), ("CERTIFICATE VIOLATED", rows[-1])
ok = [r for r in rows if r["m_exact_greedy"] is not None]
summ = {"n": len(rows), "with_attack": len(ok),
        "decided_lb_eq_ub": sum(1 for r in ok if r["m_lb_cert"] == r["m_exact_greedy"]),
        "decided_look1": sum(1 for r in ok if r["m_lb_look1"] == r["m_exact_greedy"]),
        "nontrivial": sum(1 for r in ok if r["m_exact_greedy"] > 1),
        "ratio_lb_over_ub_median": float(np.median([r["m_lb_cert"] / r["m_exact_greedy"] for r in ok])) if ok else None,
        "ratio_lb_over_ub_q10_q90": [float(np.quantile([r["m_lb_cert"] / r["m_exact_greedy"] for r in ok], q)) for q in (0.1, 0.9)] if ok else None}
print(json.dumps(summ))
json.dump({"summary": summ, "rows": rows}, open(f"exp10_out_{seed}_lam{LAM}.json", "w"))
