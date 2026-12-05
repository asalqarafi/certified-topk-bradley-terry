"""exp20 (BT-20): formal half-point intervention model on the EPL 2023-24 full season and exact radii.

Model. Match g = (home h_g, away a_g, r_g), r_g in {0, 1/2, 1} = home share (draw = 1/2). An intervention
replaces r by r' in {0,1/2,1}^G; its cost is sum_g 2|r'_g - r_g| (number of half-point steps; a win -> loss
change costs 2, i.e. two consecutive steps win -> draw -> loss on the same match). Totals W_i (in half points)
change by the moved half points. The schedule N is unchanged, so N_ij = 2 stays balanced and, by T3a, the BT
order (MLE or symmetric ridge) equals the order of W, ties included.
  kappa_le(S) = min cost such that min_S W <= max_notS W   (= kappa_rank, strict top-k destroyed)
  kappa_lt(S) = min cost such that min_S W <  max_notS W
Three independent computations: (1) closed formula per pair (2-reductions on mutual matches first),
(2) exact dynamic programme over the matches of i and j (max reduction of W_i - W_j for each budget),
(3) explicit match-level witnesses applied to the match list, totals recomputed in exact rationals, and
for the strict witness the BT refit (MLE and ridge 0.5) checked by the rigorous verifier.
Also: the T4 / T4+R / T2b certificates for the full season are re-checked rigorously (unit = 1/2)."""
import json, sys
from fractions import Fraction as Fr
import numpy as np, pandas as pd
from bt import fit, topk
import rigorous as rg
from audit_common import audit

df = pd.read_csv(sys.argv[1]); df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
df = df.sort_values(["Date", "Time"]).reset_index(drop=True)
teams = sorted(set(df.HomeTeam) | set(df.AwayTeam)); idx = {t: i for i, t in enumerate(teams)}; n = len(teams)
M = [(idx[r.HomeTeam], idx[r.AwayTeam], Fr(1) if r.FTR == "H" else Fr(0) if r.FTR == "A" else Fr(1, 2)) for _, r in df.iterrows()]


def totals(matches):
    W = [Fr(0)] * n
    for h, a, r in matches:
        W[h] += r; W[a] += 1 - r
    return W


W0 = totals(M)
order = sorted(range(n), key=lambda i: -W0[i])


def pair_options(i, j):
    """per match touching i or j: list of (cost, reduction of W_i - W_j in half points) options."""
    opts = []
    for g, (h, a, r) in enumerate(M):
        if {h, a} == {i, j}:
            si = r if h == i else 1 - r            # i's share
            opts.append((g, [(c, 2 * c) for c in range(0, int(2 * si) + 1)]))
        elif i in (h, a):
            si = r if h == i else 1 - r
            opts.append((g, [(c, c) for c in range(0, int(2 * si) + 1)]))
        elif j in (h, a):
            sj = r if h == j else 1 - r
            opts.append((g, [(c, c) for c in range(0, int(2 * (1 - sj)) + 1)]))
    return opts


def dp_min_cost(i, j, need):
    """exact DP: minimal cost to reduce (W_i - W_j) in half points by at least `need`."""
    if need <= 0: return 0
    INF = 10 ** 9; best = {0: 0}                    # cost -> max reduction
    for _, op in pair_options(i, j):
        nb = dict(best)
        for c0, r0 in best.items():
            for c, r in op:
                if c == 0: continue
                if r0 + r > nb.get(c0 + c, -1): nb[c0 + c] = r0 + r
        best = nb
    ok = [c for c, r in best.items() if r >= need]
    return min(ok) if ok else INF


def formula_min_cost(i, j, need):
    if need <= 0: return 0
    mutual = sum(int(2 * (r if h == i else 1 - r)) for h, a, r in M if {h, a} == {i, j})
    s2 = min(mutual, (need + 1) // 2)
    return s2 + max(0, need - 2 * s2)


def witness(i, j, need):
    """explicit modification: mutual matches first (i's half points -> j), then i's other points, then j's gains."""
    Mm = list(M); cost = 0; red = 0
    def push(g, newr, c, r):
        nonlocal cost, red
        Mm[g] = (Mm[g][0], Mm[g][1], newr); cost += c; red += r
    for g, (h, a, r) in enumerate(M):
        if red >= need: break
        if {h, a} == {i, j}:
            si = r if h == i else 1 - r
            steps = min(int(2 * si), (need - red + 1) // 2)
            if steps: push(g, (r - Fr(steps, 2)) if h == i else (r + Fr(steps, 2)), steps, 2 * steps)
    for g, (h, a, r) in enumerate(M):
        if red >= need: break
        if i in (h, a) and j not in (h, a):
            si = r if h == i else 1 - r
            steps = min(int(2 * si), need - red)
            if steps: push(g, (r - Fr(steps, 2)) if h == i else (r + Fr(steps, 2)), steps, steps)
    for g, (h, a, r) in enumerate(M):
        if red >= need: break
        if j in (h, a) and i not in (h, a):
            sj = r if h == j else 1 - r
            steps = min(int(2 * (1 - sj)), need - red)
            if steps: push(g, (r + Fr(steps, 2)) if h == j else (r - Fr(steps, 2)), steps, steps)
    return Mm, cost


def bt_data(matches):
    N = np.zeros((n, n)); Wm = np.zeros((n, n))
    for h, a, r in matches:
        N[h, a] += 1; N[a, h] += 1; Wm[h, a] += float(r); Wm[a, h] += float(1 - r)
    return N, Wm


out = {"model": "half-point steps, cost = sum 2|r'-r|", "totals_halfpoints": {teams[i]: int(2 * W0[i]) for i in order}, "rows": []}
for k in (1, 4, 17):
    S = set(order[:k]); T = [j for j in range(n) if j not in S]
    rec = {"k": k, "S": sorted(teams[i] for i in S)}
    for name, extra in (("le", 0), ("lt", 1)):
        best = None
        for i in S:
            for j in T:
                need = int(2 * (W0[i] - W0[j])) + extra
                f = formula_min_cost(i, j, need); d = dp_min_cost(i, j, need)
                assert f == d, ("formula != DP", teams[i], teams[j], f, d)
                if best is None or f < best[0]: best = (f, i, j, need)
        f, i, j, need = best
        Mm, cost = witness(i, j, need)
        W1 = totals(Mm)
        viol = (W1[i] <= W1[j]) if extra == 0 else (W1[i] < W1[j])
        assert cost == f and viol
        r = {"kappa": f, "pair": [teams[i], teams[j]], "witness_cost": cost, "witness_totals": [str(W1[i]), str(W1[j])],
             "changed_matches": [[teams[Mm[g][0]], teams[Mm[g][1]], str(M[g][2]), str(Mm[g][2])] for g in range(len(M)) if Mm[g][2] != M[g][2]]}
        N1, Wm1 = bt_data(Mm)
        if extra == 0:
            r["bt"] = "exact tie W_i = W_j: theta_i = theta_j exactly by T3a (balanced N_ij = 2)" if W1[i] == W1[j] else "strict"
        else:
            for lam in (0.0, 0.5):
                th = fit(N1, Wm1.sum(1), lam=lam, tol=1e-13)
                inst = rg.Inst(N1.tolist(), Wm1.tolist(), lam, 0.5)
                from cert3 import mu_hint
                v = rg.verify_gap(inst, sorted(S), th.tolist(), mu_hint(N1, th) if lam == 0 else None, -1)
                r[f"bt_rigorous_reversed_lam{lam}"] = [bool(v[0]), v[1]]
        rec[name] = r
    print(json.dumps(rec), flush=True); out["rows"].append(rec)

# rigorous re-check of the T2b / T4 / T4+R certificates on the full season (unit = 1/2)
N0, Wm0 = bt_data(M)
out["certificates"] = []
for lam in (0.0, 0.5):
    th = fit(N0, Wm0.sum(1), lam=lam, tol=1e-13)
    for k in (1, 4, 17):
        a = audit(N0, Wm0, topk(th, k), lam, 0.5, mmax=40, do_attack=False)
        out["certificates"].append({"lam": lam, "k": k, **{key: a[key] for key in ("t2b_all", "t2b_edges", "t4", "t4_look1") if key in a},
                                    "t4_down": a.get("t4_down")})
        print(lam, k, {key: (a[key]["m"], a[key]["rig"]) for key in ("t2b_all", "t4", "t4_look1")}, flush=True)
json.dump(out, open("exp20_out.json", "w"), indent=1)
