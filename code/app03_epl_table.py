"""app03 (BT-11): EPL 2023-24 final table (380 matches; draws = half wins; step = half point = U).
Per lam in {0, 0.5} and k in {1,4,17}: margin, T2b certified steps, cert2, cert2+lookahead(depth 1),
first-order count, greedy exact attack (upper bound); MLE existence radius (min directed cut / U).
Usage: app03_epl_table.py E0.csv"""
import itertools, json, sys
import numpy as np, pandas as pd
NEAR_TIE = []
from bt import fit, laplacian, resist, topk, margin, mle_exists
from cert2 import certified_m, certified_m_lookahead
U = 0.5
df = pd.read_csv(sys.argv[1]); df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
df = df.sort_values(["Date", "Time"]).reset_index(drop=True)
teams = sorted(set(df.HomeTeam) | set(df.AwayTeam)); idx = {t: i for i, t in enumerate(teams)}; n = len(teams)
N = np.zeros((n, n)); Wm = np.zeros((n, n))
for _, r in df.iterrows():
    h, a = idx[r.HomeTeam], idx[r.AwayTeam]; N[h, a] += 1; N[a, h] += 1
    if r.FTR == "H": Wm[h, a] += 1
    elif r.FTR == "A": Wm[a, h] += 1
    else: Wm[h, a] += .5; Wm[a, h] += .5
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

def first_order_steps(N, Wm, S, th, mmax):
    LAM_ = LAM
    _, Lp = resist(laplacian(N, th), LAM_); T = [j for j in range(n) if j not in S]; best = None
    for i in S:
        for j in T:
            v = Lp[i] - Lp[j]
            effs = sorted(U * (v[b] - v[a]) for a in range(n) for b in range(n) for _ in range(int(round(Wm[a, b] / U))))
            acc = th[i] - th[j]
            for m, e in enumerate(effs[:mmax], 1):
                acc += e
                if acc <= 0:
                    best = m if best is None else min(best, m); break
    return best


def greedy_steps(N, Wm, S, mmax):
    Wc = Wm.copy()
    for m in range(1, mmax + 1):
        best = None
        for a in range(n):
            for b in range(n):
                if Wc[a, b] < U - 1e-9: continue
                W2 = Wc.copy(); W2[a, b] -= U; W2[b, a] += U
                if LAM == 0 and not mle_exists(W2): continue
                mg = margin(fit(N, W2.sum(1), lam=LAM), S)
                if best is None or mg < best[0]: best = (mg, a, b)
        if best is None: return None
        mg, a, b = best; Wc[a, b] -= U; Wc[b, a] += U
        if mg <= 1e-9:   # tie-safe: exact ties count as breaks
            if abs(mg) <= 1e-9: NEAR_TIE.append(float(mg))
            return m
    return None



from scipy.sparse.csgraph import maximum_flow
from scipy.sparse import csr_matrix
def min_dicut_units(Wm):
    # min over proper U of sum_{i in U, j notin U} Wm_ij, via max-flow from node 0 to t and t to 0
    C = np.rint(Wm / U).astype(np.int32); best = None
    for t in range(1, n):
        for s_, t_ in ((0, t), (t, 0)):
            f = maximum_flow(csr_matrix(C), s_, t_).flow_value
            best = f if best is None else min(best, f)
    return int(best)
out = {"kappa_exist_halfpoints": min_dicut_units(Wm), "rows": []}
for LAM in (0.0, 0.5):
    th = fit(N, Wm.sum(1), lam=LAM, tol=1e-12)
    for k in (1, 4, 17):
        S = topk(th, k)
        rec = {"lam": LAM, "k": k, "S": sorted(teams[i] for i in S) if k < 10 else sorted(teams[i] for i in range(n) if i not in S),
               "margin": float(margin(th, S)), "t2b": t2b_m(N, Wm, S, th, LAM, unit=U)[0],
               "cert2": certified_m(N, Wm, S, mmax=40, lam=LAM, unit=U),
               "cert2_look1": certified_m_lookahead(N, Wm, S, mmax=40, lam=LAM, unit=U, depth=1),
               "first_order": first_order_steps(N, Wm, S, th, 40), "greedy_attack": greedy_steps(N, Wm, S, 40)}
        rec["near_tie_in_attack"] = list(NEAR_TIE); NEAR_TIE.clear()
        print(json.dumps(rec), flush=True); out["rows"].append(rec)
json.dump(out, open("app03v2_out.json", "w"), indent=1)
