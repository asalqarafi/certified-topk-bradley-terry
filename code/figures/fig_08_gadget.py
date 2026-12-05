"""Figure 8: the transferred gadget of Theorem T3b on G = cycle C6 (alpha(G) = 3). For each of the 2^6
completions of the pending games: number of players z != x with W_z >= W_x (exact integers) and, independently,
with theta_z >= theta_x after the BT refit (T3a). Maximum over completions = alpha(G). Exact (integer totals)."""
import itertools, collections
import numpy as np
from figstyle import plt, TEXTWIDTH, BLUE, ORANGE, GRAY, INK, LIGHT, grid, save, panel
from bt import fit, mle_exists

v = 6; E = [(i, (i + 1) % v) for i in range(v)]; E = [tuple(sorted(e)) for e in E]
d = 2 * v + 3; n = 1 + v + d; X = 0; P = list(range(1, v + 1)); Z = list(range(v + 1, n))
Wm0 = np.zeros((n, n), int)
for z in Z: Wm0[X, z] = 1
for p in P: Wm0[p, X] = 1
for a in range(d):
    for s in range(1, (d - 1) // 2 + 1): Wm0[Z[a], Z[(a + s) % d]] = 1
deg = [sum(1 for e in E if u in e) for u in range(v)]
for u in range(v):                                   # fixed non-edge games: lower index wins (any choice works)
    for w in range(u + 1, v):
        if (u, w) not in E: Wm0[P[u], P[w]] = 1
for u in range(v):
    f = 1 + sum(Wm0[P[u], P[w]] for w in range(v)); r = d - deg[u] - f; assert 0 < r < d
    for i, z in enumerate(Z):
        if i < r: Wm0[P[u], z] = 1
        else: Wm0[z, P[u]] = 1
N = Wm0 + Wm0.T
for a, b in E: N[P[a], P[b]] = N[P[b], P[a]] = 1
cnt = collections.Counter()
for o in itertools.product([0, 1], repeat=len(E)):
    Wm = Wm0.copy()
    for (a, b), s in zip(E, o):
        if s: Wm[P[a], P[b]] = 1
        else: Wm[P[b], P[a]] = 1
    assert (Wm + Wm.T == N).all() and mle_exists(Wm)
    W = Wm.sum(1); th = fit(N.astype(float), W.astype(float), tol=1e-12)
    cw = sum(1 for z in range(n) if z != X and W[z] >= W[X])
    cb = sum(1 for z in range(n) if z != X and th[z] >= th[X] - 1e-9)
    assert cw == cb and max(W[z] for z in Z) < W[X]
    cnt[cw] += 1
assert max(cnt) == 3 and sum(cnt.values()) == 64
fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.3), gridspec_kw={"width_ratios": [1, 1.6]})
ang = np.pi / 2 + 2 * np.pi * np.arange(v) / v; xy = np.c_[np.cos(ang), np.sin(ang)]
I = {0, 2, 4}
for a, b in E: a1.plot(*xy[[a, b]].T, color=GRAY, lw=1.0, zorder=1)
for u in range(v):
    a1.scatter(*xy[u], s=170, color=BLUE if u in I else "white", edgecolor=BLUE, linewidth=1.2, zorder=2)
    a1.text(*xy[u], f"$p_{u+1}$", ha="center", va="center", fontsize=8, color="white" if u in I else INK, zorder=3)
a1.set_aspect("equal"); a1.axis("off"); a1.set_xlim(-1.4, 1.4); a1.set_ylim(-1.4, 1.4)
grid(a2)
ks = sorted(cnt)
a2.bar(ks, [cnt[k] for k in ks], width=0.6, color=BLUE, edgecolor="white", zorder=2)
for k in ks: a2.text(k, cnt[k] + 0.6, str(cnt[k]), ha="center", va="bottom", fontsize=8)
a2.vlines(3, cnt[3] + 4, max(cnt.values()) * 1.18, color=ORANGE, ls="--", lw=1.0)
a2.text(3.08, max(cnt.values()) * 0.95, r"$\alpha(G)=3$", color=INK, fontsize=8, va="top")
a2.set_xticks(range(0, 4)); a2.set_xlim(-0.6, 3.9); a2.set_ylim(0, max(cnt.values()) * 1.18)
a2.set_xlabel(r"$\#\{z\neq x:\ \hat\theta_z\geq\hat\theta_x\}$ in a completion")
a2.set_ylabel("completions (of 64)")
panel(a1, "a", x=0.05, y=0.98); panel(a2, "b")
save(fig, "fig_08_gadget")
