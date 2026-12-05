"""app04 (BT-19): T4 utility on public sports data with IRREGULAR schedules (T3a does not apply).
  mlb : Retrosheet 2023 MLB regular season (2430 games, binary outcomes, N_ij in {3,4,6,7,13});
        snapshots after the first G games in date order (G in {810, 1620, 2430}). unit = 1 (Flip).
  epl : football-data.co.uk Premier League 2023-24, snapshots after G matches (G in {100, 190, 280});
        draws = half wins, unit = 1/2 (one step moves one half point of one match). Unbalanced before G=380.
Every STABLE output and every attack witness is re-checked by rigorous.py. Usage: DATASET G LAM K [MMAX]"""
import csv, json, sys, time
import numpy as np
from bt import fit, topk, mle_exists
from audit_common import audit

ds, G, LAM, K = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
MMAX = int(sys.argv[5]) if len(sys.argv) > 5 else 40
if ds == "mlb":
    rows = list(csv.reader(open("data/mlb_gl2023.txt")))
    rows.sort(key=lambda r: (r[0], int(r[1])))          # stable sort by date, game number
    teams = sorted(set(r[3] for r in rows) | set(r[6] for r in rows)); idx = {t: i for i, t in enumerate(teams)}
    n = len(teams); N = np.zeros((n, n)); Wm = np.zeros((n, n)); unit = 1.0
    for r in rows[:G]:
        v, h = idx[r[3]], idx[r[6]]; vs, hs = int(r[9]), int(r[10])
        assert vs != hs
        N[v, h] += 1; N[h, v] += 1
        if vs > hs: Wm[v, h] += 1
        else: Wm[h, v] += 1
else:
    import pandas as pd
    df = pd.read_csv("data/E0_2324.csv"); df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values(["Date", "Time"]).reset_index(drop=True)
    teams = sorted(set(df.HomeTeam) | set(df.AwayTeam)); idx = {t: i for i, t in enumerate(teams)}
    n = len(teams); N = np.zeros((n, n)); Wm = np.zeros((n, n)); unit = 0.5
    for _, r in df.iloc[:G].iterrows():
        h, a = idx[r.HomeTeam], idx[r.AwayTeam]; N[h, a] += 1; N[a, h] += 1
        if r.FTR == "H": Wm[h, a] += 1
        elif r.FTR == "A": Wm[a, h] += 1
        else: Wm[h, a] += .5; Wm[a, h] += .5
balanced = len(set(N[i, j] for i in range(n) for j in range(n) if i != j)) == 1
if LAM == 0 and not mle_exists(Wm):
    rec = {"dataset": ds, "G": G, "lam": LAM, "k": K, "skip": "MLE does not exist"}
else:
    th = fit(N, Wm.sum(1), lam=LAM, tol=1e-13)
    S = topk(th, K)
    t0 = time.time()
    rec = audit(N, Wm, S, LAM, unit, mmax=MMAX)
    rec.update({"dataset": ds, "G": G, "k": K, "balanced": balanced, "S_names": [teams[i] for i in sorted(S)],
                "wall": time.time() - t0})
print(json.dumps(rec), flush=True)
json.dump(rec, open(f"app04_{ds}_{G}_{LAM}_{K}.json", "w"))
