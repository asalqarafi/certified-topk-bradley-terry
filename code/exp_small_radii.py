"""exp_small_radii (BT-10, BT-08): kappa_exist (min flips destroying MLE existence) = min directed cut of the win graph,
checked against exhaustive enumeration; kappa_rank (min flips with MLE existing after the flips and top-k broken)
by exhaustive enumeration. G1 for integer data vs half-win data (range <= M log2 / a). Usage: SEED NINST MMAX"""
import itertools, json, sys
import numpy as np
from scipy.special import expit
from bt import fit, topk, margin, mle_exists

seed, ninst, MMAX = map(int, sys.argv[1:4]); rng = np.random.default_rng(seed)

def min_dicut(Wm):
    n = Wm.shape[0]; best = np.inf
    for r in range(1, n):
        for U in itertools.combinations(range(n), r):
            C = [j for j in range(n) if j not in U]
            best = min(best, Wm[np.ix_(list(U), C)].sum())
    return best

rows = []; g1 = {"int_checked": 0, "int_viol": 0, "half_checked": 0, "half_viol_Mlog2": 0, "half_viol_Mlog2_over_a": 0}
for _ in range(ninst):
    n = int(rng.integers(3, 6)); N = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.85: N[i, j] = N[j, i] = rng.integers(1, 5)
    t0 = rng.normal(0, 1, n); Wm = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            w = rng.binomial(N[i, j], expit(t0[i] - t0[j])); Wm[i, j], Wm[j, i] = w, N[i, j] - w
    if not mle_exists(Wm): continue
    th = fit(N, Wm.sum(1), tol=1e-13); k = int(rng.integers(1, n)); S = topk(th, k)
    if margin(th, S) < 1e-9: continue
    g1["int_checked"] += 1; M = N.sum() / 2
    if th.max() - th.min() > M * np.log(2) + 1e-9: g1["int_viol"] += 1
    types = [(a, b) for a in range(n) for b in range(n) if Wm[a, b] > 0]
    ke = kr = None
    for m in range(1, MMAX + 1):
        for combo in itertools.combinations_with_replacement(range(len(types)), m):
            cnt = {}
            for t in combo: cnt[t] = cnt.get(t, 0) + 1
            if any(c > Wm[types[t]] for t, c in cnt.items()): continue
            W2 = Wm.copy()
            for t, c in cnt.items():
                a, b = types[t]; W2[a, b] -= c; W2[b, a] += c
            if not mle_exists(W2):
                if ke is None: ke = m
                continue
            if kr is None and margin(fit(N, W2.sum(1), tol=1e-13), S) <= 0: kr = m
        if ke is not None and kr is not None: break
    rows.append({"n": n, "k": k, "games": int(M), "kappa_exist_enum": ke, "min_dicut": int(min_dicut(Wm)), "kappa_rank": kr})
# half-win (draw) data: random fractional with halves
for _ in range(ninst):
    n = int(rng.integers(2, 6)); N = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.85: N[i, j] = N[j, i] = rng.integers(1, 4)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            h = rng.integers(0, 2 * N[i, j] + 1); H[i, j] = h / 2; H[j, i] = N[i, j] - h / 2
    if not mle_exists(H): continue
    th = fit(N, H.sum(1), tol=1e-13); M = N.sum() / 2; g1["half_checked"] += 1
    if th.max() - th.min() > M * np.log(2) + 1e-9: g1["half_viol_Mlog2"] += 1
    if th.max() - th.min() > M * np.log(2) / 0.5 + 1e-9: g1["half_viol_Mlog2_over_a"] += 1
summ = {"instances": len(rows),
        "exist_enum_eq_dicut_when_reached": sum(1 for r in rows if r["kappa_exist_enum"] is not None and r["kappa_exist_enum"] == r["min_dicut"]),
        "exist_reached": sum(1 for r in rows if r["kappa_exist_enum"] is not None),
        "dicut_gt_MMAX_and_not_reached": sum(1 for r in rows if r["kappa_exist_enum"] is None and r["min_dicut"] > MMAX),
        "rank_lt_exist": sum(1 for r in rows if r["kappa_rank"] is not None and r["kappa_rank"] < r["min_dicut"]),
        "rank_ge_exist": sum(1 for r in rows if r["kappa_rank"] is None or r["kappa_rank"] >= r["min_dicut"]),
        "rank_none": sum(1 for r in rows if r["kappa_rank"] is None), "G1": g1}
print(json.dumps(summ)); json.dump({"summary": summ, "rows": rows}, open(f"exp_small_radii_out_{seed}.json", "w"))
