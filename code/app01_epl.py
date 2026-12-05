"""Application draft: English Premier League 2023-24 (football-data.co.uk, E0.csv).
Results in matchday order; draws count as half a win for each side (score equations accept fractional W).
For snapshots after G matches: BT MLE, top-k set S (k = 4, Champions League places), and
 - ellipsoid certificate margin  min_{i in S, j notin S} gap_ij - r sqrt(R_ij), r^2 = chi2_{n-1, 0.95}
 - pairwise (unadjusted) certificate margin with r = z_{0.975}
 - first-order and greedy-exact number of single-result changes (win<->draw<->loss steps of 1/2 point
   are not used here: a 'flip' swaps the winner of a decisive game; draws are left untouched).
Usage: app01_epl.py E0.csv
"""
import json, sys
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from bt import fit, laplacian, resist, topk, margin, mle_exists

df = pd.read_csv(sys.argv[1])
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
df = df.sort_values(["Date", "Time"]).reset_index(drop=True)
teams = sorted(set(df.HomeTeam) | set(df.AwayTeam)); idx = {t: i for i, t in enumerate(teams)}
n = len(teams); k = 4
out = {"teams": teams, "snapshots": []}
for G in (100, 150, 190, 250, 300, 380):
    N = np.zeros((n, n)); Wm = np.zeros((n, n))
    for _, r in df.iloc[:G].iterrows():
        h, a = idx[r.HomeTeam], idx[r.AwayTeam]
        N[h, a] += 1; N[a, h] += 1
        if r.FTR == "H": Wm[h, a] += 1
        elif r.FTR == "A": Wm[a, h] += 1
        else: Wm[h, a] += .5; Wm[a, h] += .5
    if not mle_exists(Wm):
        out["snapshots"].append({"G": G, "mle": "does not exist"}); continue
    th = fit(N, Wm.sum(1), tol=1e-12)
    S = sorted(topk(th, k)); T = [j for j in range(n) if j not in S]
    R, _ = resist(laplacian(N, th))
    r_ell = np.sqrt(chi2.ppf(0.95, n - 1)); z = norm.ppf(0.975)
    zb = norm.ppf(1 - 0.05 / (2 * k * (n - k)))
    m_ell = min(th[i] - th[j] - r_ell * np.sqrt(R[i, j]) for i in S for j in T)
    m_pw = min(th[i] - th[j] - z * np.sqrt(R[i, j]) for i in S for j in T)
    m_bonf = min(th[i] - th[j] - zb * np.sqrt(R[i, j]) for i in S for j in T)
    order = np.argsort(-th)
    out["snapshots"].append({"G": G, "top": [teams[i] for i in order[:6]],
                             "theta_top6": [round(float(th[i]), 3) for i in order[:6]],
                             "S": [teams[i] for i in S], "gap_k_k1": float(th[order[k - 1]] - th[order[k]]),
                             "r_ellipsoid": float(r_ell), "cert_ellipsoid": float(m_ell),
                             "cert_pairwise_unadjusted": float(m_pw), "cert_bonferroni_kn-k": float(m_bonf)})
print(json.dumps(out, indent=1))
json.dump(out, open("app01_out.json", "w"), indent=1)
