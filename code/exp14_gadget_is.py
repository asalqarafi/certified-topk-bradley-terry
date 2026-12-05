"""exp14 (BT-12): brute-force check of the INDEPENDENT SET -> UNIVERSAL-MEMBER gadget (round robin, one game
per pair, pending results on the edges of G). For every orientation of E: win totals, BT MLE (refit),
strong connectivity, #{z != x : theta_z >= theta_x} (BT) and #{z: W_z >= W_x}; check max = alpha(G).
Usage: SEED NGRAPHS VMAX"""
import itertools, json, sys
import numpy as np
from bt import fit, mle_exists

seed, ngraphs, vmax = map(int, sys.argv[1:4]); rng = np.random.default_rng(seed)


def alpha(v, E):
    best = 0
    for r in range(v + 1):
        for I in itertools.combinations(range(v), r):
            s = set(I)
            if all(not (a in s and b in s) for a, b in E): best = max(best, r)
    return best


def build(v, E):
    d = 2 * v + 3; n = 1 + v + d; X = 0; P = list(range(1, v + 1)); Z = list(range(v + 1, n))
    Wm = np.zeros((n, n), int); pend = set(tuple(sorted(e)) for e in E)
    for z in Z: Wm[X, z] = 1
    for p in P: Wm[p, X] = 1
    for a in range(d):                                     # regular tournament on Z
        for s in range(1, (d - 1) // 2 + 1):
            Wm[Z[a], Z[(a + s) % d]] = 1
    deg = [sum(1 for e in E if u in e) for u in range(v)]
    for u in range(v):
        for w in range(u + 1, v):
            if (u, w) not in pend:
                if rng.random() < 0.5: Wm[P[u], P[w]] = 1
                else: Wm[P[w], P[u]] = 1
    for u in range(v):
        f = 1 + sum(Wm[P[u], P[w]] for w in range(v))
        r = d - deg[u] - f; assert 0 < r < d, (r, d)
        for idx, z in enumerate(Z):
            if idx < r: Wm[P[u], z] = 1
            else: Wm[z, P[u]] = 1
    return Wm, n, X, P


bad = 0; checked = 0; out = []
for g in range(ngraphs):
    v = int(rng.integers(1, vmax + 1)); E = [(a, b) for a in range(v) for b in range(a + 1, v) if rng.random() < 0.45]
    Wm0, n, X, P = build(v, E); N = Wm0 + Wm0.T
    for e in E: N[P[e[0]], P[e[1]]] = N[P[e[1]], P[e[0]]] = 1
    al = alpha(v, E); mx_bt = mx_w = 0; allexist = True
    for orient in itertools.product([0, 1], repeat=len(E)):
        Wm = Wm0.copy()
        for (a, b), o in zip(E, orient):
            if o: Wm[P[a], P[b]] = 1
            else: Wm[P[b], P[a]] = 1
        assert (Wm + Wm.T == N).all()
        if not mle_exists(Wm): allexist = False; continue
        W = Wm.sum(1); th = fit(N, W, tol=1e-12)
        cnt_w = sum(1 for z in range(n) if z != X and W[z] >= W[X])
        cnt_bt = sum(1 for z in range(n) if z != X and th[z] >= th[X] - 1e-9)
        mx_w = max(mx_w, cnt_w); mx_bt = max(mx_bt, cnt_bt); checked += 1
    ok = allexist and mx_w == al and mx_bt == al
    bad += (not ok)
    out.append({"v": v, "edges": len(E), "alpha": al, "max_count_W": mx_w, "max_count_BT": mx_bt, "all_MLE_exist": allexist, "ok": ok})
print(json.dumps({"graphs": ngraphs, "orientations_checked": checked, "failures": bad}))
json.dump(out, open(f"exp14_out_{seed}.json", "w"))
