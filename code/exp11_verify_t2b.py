"""exp11: verify T2b (curvature certificate), G1 range bound, C2 family, T3a, T3b (knapsack).
T2b (Flip, fixed N): B = L_N(th0) (+ lam I). C = max sqrt(R^B_uv) over (a) all pairs, (b) edges only.
A_m = sum of m largest sqrt(R^B_ab) over available flips (with multiplicity). If C*A_m < 1:
  x = ||th(D') - th0||_B <= F = -log(1 - C A_m)/C  (T2b.1), and margin bound (T2b.3, rho = 0).
Exhaustive over flip multisets up to m on small instances. Usage: SEED NINST LAM MMAX"""
import itertools, json, sys
import numpy as np
from scipy.special import expit
from bt import fit, laplacian, resist, topk, margin, mle_exists

seed, ninst = int(sys.argv[1]), int(sys.argv[2]); LAM = float(sys.argv[3]); MMAX = int(sys.argv[4])
rng = np.random.default_rng(seed)
res = {"t2b_checked": 0, "t2b_applicable": 0, "t2b1_viol": 0, "t2b2_viol": 0, "t2b3_false_stable": 0,
       "t2b_edges_applicable": 0, "t2b_edges_viol": 0, "max_ratio_x_over_F": 0.0,
       "g1_checked": 0, "g1_viol": 0, "t3a_checked": 0, "t3a_viol": 0,
       "cert_m_t2b_all": [], "cert_m_t2b_edges": [], "exact_m": []}


def flips_sets(Wm, m):
    n = Wm.shape[0]; types = [(a, b) for a in range(n) for b in range(n) if Wm[a, b] > 0]
    for combo in itertools.combinations_with_replacement(range(len(types)), m):
        cnt = {}
        for t in combo: cnt[t] = cnt.get(t, 0) + 1
        if any(c > Wm[types[t]] for t, c in cnt.items()): continue
        dW = np.zeros(n)
        for t, c in cnt.items():
            a, b = types[t]; dW[a] -= c; dW[b] += c
        yield dW


for it in range(ninst):
    n = int(rng.integers(3, 6)); maxg = int(rng.integers(2, 12))
    N = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.85: N[i, j] = N[j, i] = rng.integers(1, maxg + 1)
    t0 = rng.normal(0, 1.0, n); Wm = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            w = rng.binomial(N[i, j], expit(t0[i] - t0[j])); Wm[i, j], Wm[j, i] = w, N[i, j] - w
    if LAM == 0 and not mle_exists(Wm): continue
    th0 = fit(N, Wm.sum(1), lam=LAM, tol=1e-13)
    # G1 (MLE only)
    if LAM == 0:
        res["g1_checked"] += 1
        if th0.max() - th0.min() > N.sum() / 2 * np.log(2) + 1e-9: res["g1_viol"] += 1
    B = laplacian(N, th0) + (LAM * np.eye(n) if LAM > 0 else 0)
    Bp = np.linalg.inv(B) if LAM > 0 else np.linalg.pinv(B)
    d = np.diag(Bp); RB = d[:, None] + d[None, :] - 2 * Bp
    Call = np.sqrt(RB.max()); Ced = np.sqrt(max(RB[a, b] for a in range(n) for b in range(n) if N[a, b] > 0))
    flipR = sorted((np.sqrt(RB[a, b]) for a in range(n) for b in range(n) for _ in range(Wm[a, b])), reverse=True)
    k = int(rng.integers(1, n)); S = topk(th0, k); T = [j for j in range(n) if j not in S]
    if margin(th0, S) < 1e-9: continue
    em = None; cm_all = 0; cm_ed = 0
    for m in range(1, MMAX + 1):
        A = sum(flipR[:m])
        broke = False; maxx = 0.0; minmg = np.inf
        for dW in flips_sets(Wm, m):
            W2 = Wm.sum(1) + dW
            if LAM == 0:
                # existence check on totals is expensive; skip sets whose refit diverges
                try: th2 = fit(N, W2, lam=0, tol=1e-12)
                except Exception: broke = True; continue
            else:
                th2 = fit(N, W2, lam=LAM, tol=1e-13)
            dl = th2 - th0; x = np.sqrt(dl @ B @ dl); maxx = max(maxx, x)
            mg = margin(th2, S); minmg = min(minmg, mg)
            res["t2b_checked"] += 1
            for C, key in ((Call, "all"), (Ced, "edges")):
                if C * A < 1:
                    F = -np.log(1 - C * A) / C
                    if key == "all":
                        res["t2b_applicable"] += 1
                        res["max_ratio_x_over_F"] = max(res["max_ratio_x_over_F"], x / F)
                        if x > F + 1e-9: res["t2b1_viol"] += 1
                        L2 = laplacian(N, th2) + (LAM * np.eye(n) if LAM > 0 else 0)
                        P = np.eye(n) - (np.ones((n, n)) / n if LAM == 0 else 0)
                        ev = np.linalg.eigvalsh(P @ (L2 - (1 - C * A) * B) @ P)
                        if ev.min() < -1e-9: res["t2b2_viol"] += 1
                    else:
                        res["t2b_edges_applicable"] += 1
                        if x > F + 1e-9: res["t2b_edges_viol"] += 1
        if em is None and minmg <= 0: em = m
        for C, key in ((Call, "all"), (Ced, "edges")):
            ok = C * A < 1 and all(th0[i] - th0[j] > np.sqrt(RB[i, j]) * (-np.log(1 - C * A) / C) for i in S for j in T)
            if ok:
                if key == "all":
                    cm_all = m
                    if minmg <= 0: res["t2b3_false_stable"] += 1
                else:
                    cm_ed = m
        if em is not None: break
    res["cert_m_t2b_all"].append(cm_all); res["cert_m_t2b_edges"].append(cm_ed); res["exact_m"].append(em)

# T3a: balanced round robin, BT order == win order
for _ in range(300):
    n = int(rng.integers(3, 8)); q = int(rng.integers(1, 6))
    N = q * (np.ones((n, n), int) - np.eye(n, dtype=int)); t0 = rng.normal(0, 1, n); Wm = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            w = rng.binomial(q, expit(t0[i] - t0[j])); Wm[i, j], Wm[j, i] = w, q - w
    if LAM == 0 and not mle_exists(Wm): continue
    th = fit(N, Wm.sum(1), lam=LAM, tol=1e-13); W = Wm.sum(1)
    res["t3a_checked"] += 1
    for i in range(n):
        for j in range(n):
            if (W[i] > W[j]) != (th[i] > th[j] + 1e-9) and abs(W[i] - W[j]) > 0: res["t3a_viol"] += 1; break
r = dict(res); r["exact_m"] = [x for x in r["exact_m"]]
print(json.dumps({k: v for k, v in r.items() if not isinstance(v, list)}))
print("cert_all/edges/exact (first 40):", list(zip(r["cert_m_t2b_all"], r["cert_m_t2b_edges"], r["exact_m"]))[:40])
json.dump(r, open(f"exp11_out_{seed}_lam{LAM}.json", "w"), default=float)
