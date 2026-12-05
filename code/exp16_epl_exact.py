"""exp16 (BT-16 on the EPL final table): exact resolution of the BT-11 discrepancy.

EPL 2023-24 is a double round robin (N_ij = 2 for all i != j), hence a balanced schedule; Flip/half-point
steps keep it balanced. By T3a (MLE and ridge) the BT order equals the order of win totals, ties included.
So the breaking radius of a top-k set is an integer-arithmetic quantity:
  kappa_tie(S)    = min #steps s.t. min_S W <= max_{not S} W  (S no longer the strict unique top-k)
  kappa_strict(S) = min #steps s.t. min_S W <  max_{not S} W  (some outsider strictly above an insider)
Per pair (i in S, j not in S): gap g (in half points); a step on a mutual game where i holds a half point
reduces g by 2, any other step by at most 1 (capacity of other steps is never binding here, checked).
Also: brute-force over all single and double steps (integer totals) to confirm the formula for m <= 2,
float fits of the worst single step at two tolerances, and a rigorous a-posteriori enclosure of the
ridge estimate (||theta_hat - theta_tilde||_2 <= ||grad||_2 / lam, residual in 60-digit mpmath).
Usage: exp16_epl_exact.py E0.csv"""
import itertools, json, sys
import numpy as np, pandas as pd
import mpmath as mp
from bt import fit, margin, topk

mp.mp.dps = 60
df = pd.read_csv(sys.argv[1])
teams = sorted(set(df.HomeTeam) | set(df.AwayTeam)); idx = {t: i for i, t in enumerate(teams)}; n = len(teams)
N = np.zeros((n, n), int); H = np.zeros((n, n), int)     # H[a,b] = half points of a in games vs b
for _, r in df.iterrows():
    h, a = idx[r.HomeTeam], idx[r.AwayTeam]; N[h, a] += 1; N[a, h] += 1
    if r.FTR == "H": H[h, a] += 2
    elif r.FTR == "A": H[a, h] += 2
    else: H[h, a] += 1; H[a, h] += 1
assert all(N[i, j] == 2 for i in range(n) for j in range(n) if i != j), "not balanced"
Wh = H.sum(1)                                             # totals in half points (integers)
order = sorted(range(n), key=lambda i: -Wh[i])
out = {"balanced_double_rr": True, "totals_halfpoints": {teams[i]: int(Wh[i]) for i in order}}


def pair_steps(i, j, strict):
    g = Wh[i] - Wh[j] + (1 if strict else 0)              # need reduction >= g
    if g <= 0: return 0
    c = H[i, j]                                           # mutual steps (each -2)
    s2 = min(c, (g + 1) // 2)
    rem = g - 2 * s2
    return s2 + max(0, rem)


def kappa(S, strict):
    T = [j for j in range(n) if j not in S]
    best = min((pair_steps(i, j, strict), teams[i], teams[j]) for i in S for j in T)
    return best


steps = [(a, b) for a in range(n) for b in range(n) if a != b for _ in range(H[a, b])]
uniq = sorted(set(steps))                                 # a step moves one half point from a to b


def violated(W, S, strict):
    T = [j for j in range(n) if j not in S]
    lo = min(W[i] for i in S); hi = max(W[j] for j in T)
    return hi > lo if strict else hi >= lo


rows = []
for k in (1, 4, 17):
    S = set(order[:k])
    rec = {"k": k, "S": sorted(teams[i] for i in S) if k < 10 else sorted(teams[i] for i in range(n) if i not in S),
           "gap_halfpoints": int(min(Wh[i] for i in S) - max(Wh[j] for j in range(n) if j not in S))}
    for strict in (False, True):
        kv, a, b = kappa(S, strict)
        rec["kappa_strict" if strict else "kappa_tie"] = int(kv); rec[("strict" if strict else "tie") + "_pair"] = [a, b]
        # brute-force confirmation for m <= 2
        bf = None
        for m in (1, 2):
            for combo in itertools.combinations_with_replacement(uniq, m):
                Hc = H.copy(); ok = True
                for a_, b_ in combo:
                    if Hc[a_, b_] < 1: ok = False; break
                    Hc[a_, b_] -= 1; Hc[b_, a_] += 1
                if ok and violated(Hc.sum(1), S, strict): bf = m; break
            if bf: break
        rec[("strict" if strict else "tie") + "_bruteforce_le2"] = bf
    rows.append(rec); print(json.dumps(rec), flush=True)
out["rows"] = rows

# BT-11 discrepancy: k=1, worst single step, float fits
S1 = {order[0]}
worst = []
for a, b in uniq:
    Hc = H.copy(); Hc[a, b] -= 1; Hc[b, a] += 1
    W = Hc.sum(1)
    if violated(W, S1, False): worst.append((teams[a], teams[b], int(W[order[0]]), int(max(W[j] for j in range(n) if j != order[0]))))
out["k1_single_steps_creating_tie_or_worse"] = worst
dis = []
for lam in (0.0, 0.5):
    for a, b in uniq:
        Hc = H.copy(); Hc[a, b] -= 1; Hc[b, a] += 1
        if not violated(Hc.sum(1), S1, False): continue
        W = Hc.sum(1) / 2.0
        for tol in (1e-10, 1e-12):
            th = fit(N.astype(float), W, tol=tol, lam=lam)
            mg = margin(th, S1)
            rec = {"lam": lam, "step": [teams[a], teams[b]], "tol": tol, "float_margin": float(mg)}
            if lam > 0:   # rigorous enclosure for ridge: strong convexity lam
                thm = [mp.mpf(float(x)) for x in th]
                g = []
                for i in range(n):
                    s = mp.mpf(W[i]) - lam * thm[i]
                    for j in range(n):
                        if j != i: s -= N[i, j] / (1 + mp.e ** (thm[j] - thm[i]))
                    g.append(s)
                rad = mp.sqrt(sum(x * x for x in g)) / lam
                rec["enclosure_radius_l2"] = float(rad)
                rec["float_margin_sign_certified"] = bool(abs(mg) > 2 * rad)
            dis.append(rec)
out["k1_discrepancy_float"] = dis
print(json.dumps(dis), flush=True)
json.dump(out, open("exp16_out.json", "w"), indent=1)
