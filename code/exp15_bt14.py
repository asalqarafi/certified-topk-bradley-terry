"""exp15 (BT-14: T2b all/edges vs T4=cert2 vs T4+branch, ridge LAM): certified lower bound (cert.py: box invariance + Rayleigh + max principle + Cauchy-Schwarz)
vs first-order count vs greedy exact attack (upper bound on the exact minimum). Usage: SEED NINST"""
import json, sys
import numpy as np
NEAR_TIE = []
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
        if mg <= 1e-9:   # tie-safe: exact ties count as breaks
            if abs(mg) <= 1e-9: NEAR_TIE.append(float(mg))
            return m, (Wm - Wc).tolist()
    return None, None




def t2b_m(N, Wm, S, th0, lam, edges_only, mmax=60):
    n = N.shape[0]; B = laplacian(N, th0) + lam * np.eye(n)
    Bp = np.linalg.inv(B) if lam > 0 else np.linalg.pinv(B); d = np.diag(Bp); RB = d[:, None] + d[None, :] - 2 * Bp
    C = np.sqrt(max(RB[a, b] for a in range(n) for b in range(n) if (N[a, b] > 0 or not edges_only) and a != b))
    fl = sorted((np.sqrt(RB[a, b]) for a in range(n) for b in range(n) for _ in range(int(Wm[a, b]))), reverse=True)
    T = [j for j in range(n) if j not in S]; best = 0
    for m in range(1, mmax + 1):
        A = sum(fl[:m])
        if C * A >= 1: break
        F = -np.log(1 - C * A) / C
        if all(th0[i] - th0[j] > np.sqrt(RB[i, j]) * F for i in S for j in T): best = m
        else: break
    return best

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
    t2a = t2b_m(N, Wm, S, th, LAM, False) + 1; t2e = t2b_m(N, Wm, S, th, LAM, True) + 1
    mi = first_order_m(N, Wm, S, mmax)
    me, wit = greedy_exact(N, Wm, S, mmax)
    rows.append({"n": n, "k": k, "games": int(N.sum() // 2), "m_lb_cert": mlb, "m_lb_look1": mlb1, "m_lb_t2b_all": t2a, "m_lb_t2b_edges": t2e, "lb_reason": why,
                 "m_first_order": mi, "m_exact_greedy": me, "near_tie_in_attack": list(NEAR_TIE)})
    NEAR_TIE.clear()
    assert me is None or max(mlb, mlb1, t2a, t2e) <= me, ("CERTIFICATE VIOLATED", rows[-1])
ok = [r for r in rows if r["m_exact_greedy"] is not None]
summ = {"n": len(rows), "with_attack": len(ok),
        "decided_lb_eq_ub": sum(1 for r in ok if r["m_lb_cert"] == r["m_exact_greedy"]),
        "decided_look1": sum(1 for r in ok if r["m_lb_look1"] == r["m_exact_greedy"]),
        "decided_t2b_all": sum(1 for r in ok if r["m_lb_t2b_all"] == r["m_exact_greedy"]),
        "decided_t2b_edges": sum(1 for r in ok if r["m_lb_t2b_edges"] == r["m_exact_greedy"]),
        "mean_lb": {key: float(np.mean([r[key] for r in ok])) for key in ("m_lb_t2b_all", "m_lb_t2b_edges", "m_lb_cert", "m_lb_look1", "m_exact_greedy")},
        "near_tie_instances": sum(1 for r in rows if r["near_tie_in_attack"]),
        "nontrivial": sum(1 for r in ok if r["m_exact_greedy"] > 1),
        "ratio_lb_over_ub_median": float(np.median([r["m_lb_cert"] / r["m_exact_greedy"] for r in ok])) if ok else None,
        "ratio_lb_over_ub_q10_q90": [float(np.quantile([r["m_lb_cert"] / r["m_exact_greedy"] for r in ok], q)) for q in (0.1, 0.9)] if ok else None}
print(json.dumps(summ))
json.dump({"summary": summ, "rows": rows}, open(f"exp15v2_out_{seed}_lam{LAM}.json", "w"))
