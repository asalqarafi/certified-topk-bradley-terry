"""exp09 (C2 search): small instances where the first-order (influence) flip count exceeds the EXACT minimum
number of flips (exhaustive enumeration over flip multisets, distinct score vectors), ridge BT with LAM.
Usage: SEED NINST LAM MMAX"""
import itertools, json, sys
import numpy as np
from scipy.special import expit
from bt import fit, laplacian, resist, topk, margin

seed, ninst = int(sys.argv[1]), int(sys.argv[2]); LAM = float(sys.argv[3]); MMAX = int(sys.argv[4])
rng = np.random.default_rng(seed)


def first_order_m(N, Wm, S, th, mmax):
    n = N.shape[0]; _, Lp = resist(laplacian(N, th), LAM)
    T = [j for j in range(n) if j not in S]; best = None
    for i in S:
        for j in T:
            v = Lp[i] - Lp[j]
            effs = sorted(v[b] - v[a] for a in range(n) for b in range(n) for _ in range(int(Wm[a, b])))
            acc = th[i] - th[j]
            for m, e in enumerate(effs[:mmax], 1):
                acc += e
                if acc <= 0:
                    best = m if best is None else min(best, m); break
    return best


def exact_m(N, Wm, S, mmax):
    n = N.shape[0]; W0 = Wm.sum(1)
    types = [(a, b) for a in range(n) for b in range(n) if Wm[a, b] > 0]
    for m in range(1, mmax + 1):
        seen = set()
        for combo in itertools.combinations_with_replacement(range(len(types)), m):
            cnt = {}
            for t in combo: cnt[t] = cnt.get(t, 0) + 1
            if any(c > Wm[types[t]] for t, c in cnt.items()):
                continue
            dW = np.zeros(n)
            for t, c in cnt.items():
                a, b = types[t]; dW[a] -= c; dW[b] += c
            key = tuple(dW)
            if key in seen: continue
            seen.add(key)
            th2 = fit(N, W0 + dW, lam=LAM, tol=1e-13)
            if margin(th2, S) <= 0:
                return m, [types[t] for t in combo]
    return None, None


found = []
for it in range(ninst):
    n = int(rng.integers(3, 6)); maxg = int(rng.integers(1, 7))
    N = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.8: N[i, j] = N[j, i] = rng.integers(1, maxg + 1)
    t0 = rng.normal(0, 1.2, n); Wm = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            w = rng.binomial(N[i, j], expit(t0[i] - t0[j])); Wm[i, j], Wm[j, i] = w, N[i, j] - w
    th = fit(N, Wm.sum(1), lam=LAM, tol=1e-13)
    for k in range(1, n):
        S = topk(th, k)
        if margin(th, S) < 1e-9: continue
        mf = first_order_m(N, Wm, S, th, MMAX)
        me, wit = exact_m(N, Wm, S, MMAX)
        if me is not None and (mf is None or me < mf):
            found.append({"n": n, "k": k, "games": int(N.sum() // 2), "N": N.tolist(), "Wm": Wm.tolist(),
                          "S": sorted(S), "m_first_order": mf, "m_exact": me, "witness_flips": wit,
                          "theta": th.tolist()})
found.sort(key=lambda r: (r["games"], r["n"]))
print(json.dumps({"ninst": ninst, "found": len(found), "smallest": found[:3]}, default=int)[:3000])
json.dump(found, open(f"exp09_out_{seed}_lam{LAM}.json", "w"), default=int)
