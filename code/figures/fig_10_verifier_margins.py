"""Figure 10: the rigorous verifier (BT-17) on all audited instances (exp18, exp19). (a) Radius of the
certified centre enclosure ||theta_hat - theta_tilde||_2 <= delta (V1 ridge, V1' MLE). (b) Rigorous lower bound
of the T4 damage margin (D3) for every verified T4 claim, against the floating-point centre margin."""
import json, os, glob
import numpy as np
from figstyle import plt, TEXTWIDTH, BLUE, ORANGE, METHOD, GRAY, INK, grid, save, panel, RES

R = [json.loads(l) for f in sorted(glob.glob(os.path.join(RES, "exp18", "*.jsonl")) + glob.glob(os.path.join(RES, "exp19", "*.jsonl"))) for l in open(f)]
assert len(R) == 440 and all(r["center_ok"] for r in R)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4))
bins = np.arange(-15.5, -8.99, 0.5)
bw = bins[1] - bins[0]; cen_ = (bins[:-1] + bins[1:]) / 2
for k, (lam, col, lab) in enumerate(((0.0, BLUE, "MLE"), (0.5, ORANGE, "ridge"))):
    v = np.log10([r["center_delta"] for r in R if r["lam"] == lam])
    assert v.min() >= bins[0] and v.max() <= bins[-1]
    h, _ = np.histogram(v, bins=bins)
    a1.bar(cen_ + (k - 0.5) * bw * 0.45, h, width=bw * 0.45, color=col, label=lab, edgecolor="white", linewidth=0.5, zorder=2)
grid(a1); a1.set_xlabel(r"$\log_{10}\delta$"); a1.set_ylabel("instances")
a1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False)
pts = [(r["margin_float"], float(r["t4"]["why"])) for r in R if r["t4"]["m"] >= 1 and r["t4"]["rig"]]
assert all(0 < b <= a for a, b in pts)
x, y = zip(*pts)
grid(a2, "both")
a2.plot([0, max(x) * 1.05], [0, max(x) * 1.05], color=GRAY, ls="--", lw=0.8)
a2.scatter(x, y, s=10, color=METHOD["t4"][1], marker="o", edgecolor="white", linewidth=0.4, zorder=3)
a2.set_xlim(0, max(x) * 1.05); a2.set_ylim(0, max(x) * 1.05)
a2.set_xlabel("centre margin (floating point)"); a2.set_ylabel("certified margin after $m$ steps")
assert len(pts) == 220
panel(a1, "a"); panel(a2, "b")
save(fig, "fig_10_verifier_margins")
