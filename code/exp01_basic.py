"""E1: maximum-principle monotonicity under single flips.
E2: is {W : th_i(W) >= th_j(W)} convex? (midpoint test on random instances)
E3: influence (first-order) vs exact minimum number of flips to break top-k, small instances."""
import itertools, json, sys
import numpy as np
from bt import mle_exists, mle_exists_W, fit, laplacian, resist, topk, margin

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
out = {}


def rand_instance(n, p_edge=0.6, maxg=4, spread=1.5):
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


# E1
viol, tests = 0, 0
for _ in range(300):
    n = rng.integers(4, 9)
    N, Wm = rand_instance(n)
    th = fit(N, Wm.sum(1))
    games = [(a, b) for a in range(n) for b in range(n) if Wm[a, b] > 0]
    a, b = games[rng.integers(len(games))]
    Wm2 = Wm.copy(); Wm2[a, b] -= 1; Wm2[b, a] += 1     # a's win over b flipped
    if not mle_exists(Wm2):
        continue
    try:
        th2 = fit(N, Wm2.sum(1))
    except ValueError:
        continue
    d = th2 - th
    tests += 1
    # source at b (gains), sink at a: expect d_b - d_c >= 0 and d_c - d_a >= 0 for all c
    if d[b] < d.max() - 1e-9 or d[a] > d.min() + 1e-9:
        viol += 1
out["E1_maxprinciple"] = {"tests": tests, "violations": viol}

# E2: midpoint convexity of {W: th_i >= th_j} along random directions within flip-reachable set
nonconvex = 0; trials = 0; example = None
for _ in range(400):
    n = rng.integers(4, 7)
    N, Wm = rand_instance(n, maxg=3)
    W0 = Wm.sum(1).astype(float)
    i, j = rng.choice(n, 2, replace=False)
    # two random fractional perturbations of pair results within [0, N]
    def rnd_W():
        U = np.triu(N * rng.random((n, n)), 1)      # wins of i over j for i<j
        Wf = U + np.tril(N - U.T, -1)                 # wins of i over j for i>j
        return Wf.sum(1)
    for _t in range(20):
        A, B = rnd_W(), rnd_W()
        if not (mle_exists_W(N, A) and mle_exists_W(N, B)):
            continue
        tA, tB, tM = fit(N, A), fit(N, B), fit(N, (A + B) / 2)
        trials += 1
        if tA[i] >= tA[j] and tB[i] >= tB[j] and tM[i] < tM[j] - 1e-9:
            nonconvex += 1
            if example is None:
                example = {"N": N.tolist(), "A": A.tolist(), "B": B.tolist(), "i": int(i), "j": int(j),
                           "gapA": tA[i] - tA[j], "gapB": tB[i] - tB[j], "gapM": tM[i] - tM[j]}
out["E2_convexity"] = {"trials": trials, "midpoint_violations": nonconvex, "example": example}


# E3: exact min flips (enumeration up to m=3) vs first-order influence prediction
def exact_min_flips(N, Wm, S, mmax=3):
    n = N.shape[0]
    games = [(a, b) for a in range(n) for b in range(n) for _ in range(Wm[a, b])]
    W0 = Wm.sum(1)
    for m in range(1, mmax + 1):
        seen = set()
        for F in itertools.combinations(range(len(games)), m):
            dW = np.zeros(n, int)
            for g in F:
                a, b = games[g]; dW[a] -= 1; dW[b] += 1
            key = tuple(dW)
            if key in seen:
                continue
            seen.add(key)
            if not mle_exists_W(N, W0 + dW):
                return m, "MLE-nonexistence"
            th = fit(N, W0 + dW)
            if margin(th, S) <= 1e-12:
                return m, list(map(int, dW))
    return None, None


def influence_min_flips(N, Wm, S, mmax=3):
    """First-order: d theta = L^+ dW; greedy over pairs (i in S, j notin S): best m flips by linear score."""
    n = N.shape[0]; W0 = Wm.sum(1)
    th = fit(N, W0); L = laplacian(N, th); _, Lp = resist(L)
    T = [j for j in range(n) if j not in S]
    best = None
    for i in S:
        for j in T:
            gap = th[i] - th[j]
            # effect of flipping a's win over b on th_i - th_j: (Lp[i]-Lp[j]) @ (e_b - e_a)
            v = Lp[i] - Lp[j]
            effs = sorted([v[b] - v[a] for a in range(n) for b in range(n) for _ in range(Wm[a, b])])
            acc = gap
            for m, e in enumerate(effs[:mmax], 1):
                acc += e
                if acc <= 0:
                    best = m if best is None else min(best, m)
                    break
    return best


rows = []
for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 60):
    n = rng.integers(4, 7)
    N, Wm = rand_instance(n, p_edge=0.7, maxg=2, spread=1.0)
    if N.sum() // 2 > 22:
        continue
    th = fit(N, Wm.sum(1))
    k = int(rng.integers(1, n))
    S = topk(th, k)
    ex, wit = exact_min_flips(N, Wm, S)
    inf = influence_min_flips(N, Wm, S)
    nonex = sum(1 for r in rows if r.get("witness") == "MLE-nonexistence")
    rows.append({"n": int(n), "k": k, "games": int(N.sum() // 2), "exact": ex, "influence": inf, "witness": wit})
out["E3_rows"] = rows
out["E3_summary"] = {
    "n": len(rows),
    "influence_says_stable_but_exact_breaks": sum(1 for r in rows if r["exact"] is not None and (r["influence"] is None or r["influence"] > r["exact"])),
    "influence_underestimates": sum(1 for r in rows if r["influence"] is not None and (r["exact"] is None or r["influence"] < r["exact"])),
    "agree": sum(1 for r in rows if r["influence"] == r["exact"]),
}
print(json.dumps({k: v for k, v in out.items() if k != "E3_rows"}, indent=1, default=float))
json.dump(out, open("exp01_out.json", "w"), default=float)
