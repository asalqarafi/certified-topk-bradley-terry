"""exp12: T2b certified flip count (edges-only C, rho=0) vs cert2 vs greedy at EPL scale; C2 family; T3b knapsack."""
import itertools, json, sys
import numpy as np, pandas as pd
from bt import fit, laplacian, resist, topk, margin
from cert2 import certified_m

def t2b_m(N, Wm, S, th0, lam, unit=1.0, mmax=60):
    n = N.shape[0]; B = laplacian(N, th0) + lam * np.eye(n)
    Bp = np.linalg.inv(B) if lam > 0 else np.linalg.pinv(B); d = np.diag(Bp); RB = d[:, None] + d[None, :] - 2 * Bp
    C = np.sqrt(max(RB[a, b] for a in range(n) for b in range(n) if N[a, b] > 0))
    fl = sorted((unit * np.sqrt(RB[a, b]) for a in range(n) for b in range(n) for _ in range(int(round(Wm[a, b] / unit)))), reverse=True)
    T = [j for j in range(n) if j not in S]; best = 0
    for m in range(1, mmax + 1):
        A = sum(fl[:m])
        if C * A >= 1: break
        F = -np.log(1 - C * A) / C
        if all(th0[i] - th0[j] > np.sqrt(RB[i, j]) * F for i in S for j in T): best = m
        else: break
    return best, float(C), float(fl[0])

out = {}
df = pd.read_csv("data/E0_2324.csv"); df["Date"] = pd.to_datetime(df["Date"], dayfirst=True); df = df.sort_values(["Date", "Time"])
teams = sorted(set(df.HomeTeam) | set(df.AwayTeam)); idx = {t: i for i, t in enumerate(teams)}; n = len(teams)
N = np.zeros((n, n)); Wm = np.zeros((n, n))
for _, r in df.iterrows():
    h, a = idx[r.HomeTeam], idx[r.AwayTeam]; N[h, a] += 1; N[a, h] += 1
    if r.FTR == "H": Wm[h, a] += 1
    elif r.FTR == "A": Wm[a, h] += 1
    else: Wm[h, a] += .5; Wm[a, h] += .5
for lam in (0.0, 0.5):
    th = fit(N, Wm.sum(1), lam=lam, tol=1e-12)
    for k in (1, 4, 17):
        S = topk(th, k)
        out[f"EPL380_lam{lam}_k{k}"] = {"t2b": t2b_m(N, Wm, S, th, lam, unit=0.5), "cert2": certified_m(N, Wm, S, mmax=40, lam=lam, unit=0.5)}
# synthetic: big balanced-ish league, many games per pair
rng = np.random.default_rng(7)
for M in (10, 40, 160):
    n2 = 8; N2 = M * (np.ones((n2, n2)) - np.eye(n2)); t0 = np.linspace(1.2, -1.2, n2); W2 = np.zeros((n2, n2))
    for i in range(n2):
        for j in range(i + 1, n2):
            w = rng.binomial(M, 1 / (1 + np.exp(t0[j] - t0[i]))); W2[i, j], W2[j, i] = w, M - w
    th = fit(N2, W2.sum(1), tol=1e-12); S = topk(th, 3)
    out[f"RR8_M{M}_k3"] = {"t2b": t2b_m(N2, W2, S, th, 0.0), "cert2": certified_m(N2, W2, S, mmax=60), "margin": float(margin(th, S))}
# C2 family (Drop): w = 3l wins, l losses, drop 2l+1 wins
c2 = []
for l in range(2, 8):
    w = 3 * l; m = 2 * l + 1
    glin = np.log(w / l) - m / w; g = np.log((w - m) / l)
    N3 = np.array([[0, w + l], [w + l, 0]], float); th = fit(N3, np.array([w, l], float), tol=1e-14)
    th2 = fit(np.array([[0, w + l - m], [w + l - m, 0]], float), np.array([w - m, l], float), tol=1e-14)
    c2.append({"l": l, "glin": glin, "g_exact_closed": g, "g_exact_refit": th2[0] - th2[1], "g0_refit_minus_closed": (th[0] - th[1]) - np.log(w / l)})
out["C2_family"] = c2
# T3b knapsack reduction, all subsets on small instances
viol = 0; tested = 0
for _ in range(30):
    s = int(rng.integers(2, 6)); v = rng.integers(1, 5, s); T = int(rng.integers(1, v.sum() + 1)); q = int(max(T, 2 * v.sum())) + 1
    N4 = q * (np.ones((3, 3)) - np.eye(3))  # players i=0, j=1, h=2
    for J in itertools.product([0, 1], repeat=s):
        V = int(np.dot(J, v)); W = np.array([q - T + 2 * V, q + T, q - 2 * V], float)  # i, j, h
        th = fit(N4, W, tol=1e-13); tested += 1
        broke = th[0] >= th[1] - 1e-12
        if broke != (V >= T): viol += 1
out["T3b"] = {"subsets_tested": tested, "equivalence_violations": viol}
print(json.dumps(out, indent=1, default=float))
json.dump(out, open("exp12_out.json", "w"), indent=1, default=float)
