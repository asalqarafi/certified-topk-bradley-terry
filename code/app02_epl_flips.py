"""app02: EPL 2023-24 (football-data.co.uk E0.csv). Draws = half a win each. Perturbation step = move one
half-point of one match from a to b (win->draw or draw->loss). For snapshots after G matches and k in K:
  certified m (cert2, sound lower bound - 1), first-order step count, greedy exact attack (upper bound).
Usage: app02_epl_flips.py E0.csv LAM"""
import json, sys
import numpy as np
import pandas as pd
from bt import fit, laplacian, resist, topk, margin, mle_exists
from cert2 import certified_m

LAM = float(sys.argv[2]); U = 0.5
df = pd.read_csv(sys.argv[1]); df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
df = df.sort_values(["Date", "Time"]).reset_index(drop=True)
teams = sorted(set(df.HomeTeam) | set(df.AwayTeam)); idx = {t: i for i, t in enumerate(teams)}; n = len(teams)


def first_order_steps(N, Wm, S, th, mmax):
    _, Lp = resist(laplacian(N, th), LAM); T = [j for j in range(n) if j not in S]; best = None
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
        if mg <= 0: return m
    return None


out = []
for G in (100, 190, 280, 380):
    N = np.zeros((n, n)); Wm = np.zeros((n, n))
    for _, r in df.iloc[:G].iterrows():
        h, a = idx[r.HomeTeam], idx[r.AwayTeam]; N[h, a] += 1; N[a, h] += 1
        if r.FTR == "H": Wm[h, a] += 1
        elif r.FTR == "A": Wm[a, h] += 1
        else: Wm[h, a] += .5; Wm[a, h] += .5
    if LAM == 0 and not mle_exists(Wm):
        out.append({"G": G, "mle": "none"}); continue
    th = fit(N, Wm.sum(1), lam=LAM, tol=1e-12)
    for k in (1, 4, 17):
        S = topk(th, k); mmax = 40
        cm = certified_m(N, Wm, S, mmax=mmax, lam=LAM, unit=U)
        fo = first_order_steps(N, Wm, S, th, mmax); gr = greedy_steps(N, Wm, S, mmax)
        rec = {"G": G, "k": k, "S_names": [teams[i] for i in sorted(S, key=lambda i: -th[i])] if k < 10 else
               [teams[i] for i in range(n) if i not in S], "margin": float(margin(th, S)),
               "certified_steps": cm, "first_order_steps": fo, "greedy_attack_steps": gr}
        print(json.dumps(rec)); out.append(rec)
json.dump(out, open(f"app02_out_lam{LAM}.json", "w"), indent=1)
