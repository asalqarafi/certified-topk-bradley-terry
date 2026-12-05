"""exp17: numerical checks of T4a (transfer bound, lam = 0 and lam > 0), lemma D1 (spectral perturbation of
the inverse) and T3a with ridge (balanced round robin: theta order = win order, ties included).
Usage: exp17_lemmas.py SEED"""
import json, sys
import numpy as np
from bt import fit
seed = int(sys.argv[1]); rng = np.random.default_rng(seed)
out = {"T4a": {"checks": 0, "viol": 0, "max_ratio": 0.0}, "D1": {"checks": 0, "viol": 0, "max_ratio": 0.0},
       "T3a_ridge": {"instances": 0, "viol": 0, "ties_checked": 0}}


def rand_lap(n):
    while True:
        C = np.triu(rng.random((n, n)) < rng.uniform(0.3, 1), 1) * rng.exponential(1, (n, n))
        C = C + C.T
        L = np.diag(C.sum(1)) - C
        if np.linalg.matrix_rank(L) == n - 1: return L


for _ in range(3000):
    n = int(rng.integers(3, 12)); L = rand_lap(n); lam = float(rng.choice([0.0, rng.exponential(0.5)]))
    Hi = np.linalg.inv(L + lam * np.eye(n)) if lam > 0 else np.linalg.pinv(L)
    def b(x, y):
        v = np.zeros(n); v[x] = 1; v[y] = -1; return v
    for _ in range(20):
        x, y, a, c = rng.integers(0, n, 4)
        if x == y or a == c: continue
        Rxy = b(x, y) @ Hi @ b(x, y); Rab = b(a, c) @ Hi @ b(a, c)
        t = abs(b(x, y) @ Hi @ b(a, c)); bound = min(Rxy, Rab, np.sqrt(Rxy * Rab))
        out["T4a"]["checks"] += 1; out["T4a"]["max_ratio"] = max(out["T4a"]["max_ratio"], t / bound)
        if t > bound * (1 + 1e-9) + 1e-12: out["T4a"]["viol"] += 1
    # D1: rho- Hh <= Ht <= rho+ Hh with Ht = Hh conjugated by random edge-weight ratios in [r1, r2]
    C = -(L - np.diag(np.diag(L))); r = rng.uniform(0.3, 3, (n, n)); r = np.triu(r, 1); r = r + r.T
    C2 = C * r; L2 = np.diag(C2.sum(1)) - C2
    mask = C > 0; rm = min(1.0, r[mask].min()); rp = max(1.0, r[mask].max())
    kap = max(1 / rm - 1, 1 - 1 / rp)
    H1 = np.linalg.inv(L + lam * np.eye(n)) if lam > 0 else np.linalg.pinv(L)
    H2 = np.linalg.inv(L2 + lam * np.eye(n)) if lam > 0 else np.linalg.pinv(L2)
    if lam > 0 and not (rm <= 1 <= rp): continue
    for _ in range(20):
        x, y, a, c = rng.integers(0, n, 4)
        if x == y or a == c: continue
        lhs = abs(b(x, y) @ (H2 - H1) @ b(a, c)); rhs = kap * np.sqrt((b(x, y) @ H1 @ b(x, y)) * (b(a, c) @ H1 @ b(a, c)))
        out["D1"]["checks"] += 1; out["D1"]["max_ratio"] = max(out["D1"]["max_ratio"], lhs / max(rhs, 1e-300))
        if lhs > rhs * (1 + 1e-9) + 1e-12: out["D1"]["viol"] += 1

for _ in range(400):
    n = int(rng.integers(3, 9)); q = int(rng.integers(1, 4)); lam = float(rng.exponential(0.7))
    N = q * (np.ones((n, n)) - np.eye(n)); Wm = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            w = rng.integers(0, q + 1); Wm[i, j] = w; Wm[j, i] = q - w
    W = Wm.sum(1); th = fit(N, W, lam=lam, tol=1e-13)
    out["T3a_ridge"]["instances"] += 1
    for i in range(n):
        for j in range(n):
            if i == j: continue
            if W[i] == W[j]:
                out["T3a_ridge"]["ties_checked"] += 1
                if abs(th[i] - th[j]) > 1e-8: out["T3a_ridge"]["viol"] += 1
            elif (W[i] > W[j]) != (th[i] > th[j]): out["T3a_ridge"]["viol"] += 1
print(json.dumps(out)); json.dump(out, open(f"exp17_out_{seed}.json", "w"))
