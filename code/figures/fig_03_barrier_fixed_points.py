"""Figure 3: Kleene iteration from 0 versus downward iteration from the explicit ridge supersolution 2m/lam
(numerical observation, BT-18). Instance: exp18 seed 31, index 10 (ridge lam = 0.5, budget m = 2)."""
import json, os
import numpy as np
from figstyle import plt, TEXTWIDTH, BLUE, ORANGE, INK, GRAY, grid, save, RES
import cert3

r = [json.loads(l) for l in open(os.path.join(RES, "exp18", "exp18_out_31_lam0.5.jsonl"))][10]
N = np.array(r["N"], float); Wm = np.array(r["Wm"], float); S = r["S"]; lam, m, unit = 0.5, 2, 1.0
th = cert3.fit_center(N, Wm, lam); E = cert3.edges(N); F = cert3.items(Wm, unit)
G = th[:, None] - th[None, :]
up = [0.0]; upm = [0.0]; D = np.zeros(len(E))
for _ in range(60):
    Dn, _ = cert3.phi(N, G, D, E, F, m, lam, unit); D = np.maximum(D, Dn); up.append(D.max()); upm.append(D.mean())
dn = [2 * m / lam]; dnm = [2 * m / lam]; D2 = np.full(len(E), 2 * m / lam)
for _ in range(60):
    Dn, _ = cert3.phi(N, G, D2, E, F, m, lam, unit); D2 = np.minimum(D2, Dn); dn.append(D2.max()); dnm.append(D2.mean())
# consistency with the stored run: least fixed point certifies m = 2, downward limit does not
okU, _, _, iU = cert3.certify_T4(N, Wm, S, m, lam, unit, "up"); okD, _, _, iD = cert3.certify_T4(N, Wm, S, m, lam, unit, "down")
assert okU and not okD and r["t4"]["m"] == 2 and r["t4_down"]["m"] == 1
assert abs(up[-1] - 1.112023911950736 / (1 + 1e-6)) < 1e-6 and abs(dn[-1] - 7.9228199446703025) < 1e-6
fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.75, 2.7))
grid(ax)
it = np.arange(len(up))
ax.axhline(2 * m / lam, color=GRAY, lw=0.8, ls=":")
ax.text(60, 2 * m / lam + 0.12, r"explicit supersolution $2m/\lambda=8$", ha="right", va="bottom", fontsize=8, color=INK)
ax.plot(it, dn, color=ORANGE, marker="s", ms=3, markevery=5, label="downward from $2m/\\lambda$: max")
ax.plot(it, dnm, color=ORANGE, ls="--", label="downward: mean")
ax.plot(it, up, color=BLUE, marker="o", ms=3, markevery=5, label="Kleene from $0$: max")
ax.plot(it, upm, color=BLUE, ls="--", label="Kleene: mean")
ax.text(60, dnm[-1] - 0.25, f"limit: max {dn[-1]:.2f}, mean {dnm[-1]:.2f}; damage test fails", ha="right", va="top", fontsize=8)
ax.text(60, up[-1] + 0.25, f"least fixed point: max {up[-1]:.2f}, mean {upm[-1]:.2f}; certifies $m=2$", ha="right", va="bottom", fontsize=8)
ax.set_xlim(0, 60); ax.set_ylim(0, 9.2)
ax.set_xlabel("iteration $r$"); ax.set_ylabel(r"barrier $D^{(r)}$ over edges $e$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.27), ncol=2)
save(fig, "fig_03_barrier_fixed_points")
