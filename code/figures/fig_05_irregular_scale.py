"""Figure 5: irregular schedules with many games (exp19, n in {8,12}, ridge lam = 0.5, 120 instances).
Certified budget (rigorously verified) against the size of a verified attack witness; bubble area = number of
instances at that exact integer point. Points on the line y = x - 1 have their breaking radius determined."""
import json, os, glob, collections
import numpy as np
from figstyle import plt, TEXTWIDTH, METHOD, GRAY, INK, grid, save, RES

R = [json.loads(l) for f in sorted(glob.glob(os.path.join(RES, "exp19", "*lam0.5.jsonl"))) for l in open(f)]
assert len(R) == 120 and all(r["attack"]["rig"] for r in R)
keys = [("t2b_edges", "t2b"), ("t4", "t4"), ("t4_look1", "t4r")]
fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.35), sharex=True, sharey=True)
X = max(r["attack"]["m"] for r in R)
for ax, (k, mk) in zip(axes, keys):
    assert all(r[k]["rig"] for r in R if r[k]["m"] >= 1)
    c = collections.Counter((r["attack"]["m"], r[k]["m"]) for r in R)
    xs, ys, ns = zip(*[(x, y, n) for (x, y), n in c.items()])
    grid(ax, "both")
    ax.plot([1, 14], [0, 13], color=GRAY, lw=0.8, ls="--", zorder=1)
    ax.scatter(xs, ys, s=[6 + 2.5 * n for n in ns], color=METHOD[mk][1], marker=METHOD[mk][2], alpha=0.85,
               edgecolor="white", linewidth=0.6, zorder=3)
    dec = sum(1 for r in R if r[k]["m"] + 1 == r["attack"]["m"])
    ax.set_title(f"{METHOD[mk][0]}: {dec}/120 determined", fontsize=9)
    ax.set_xlim(-0.8, X + 1.5); ax.set_ylim(-0.8, 12.5)
axes[0].set_ylabel("certified budget $m$")
for ax in axes: ax.set_xlabel("verified attack size")
save(fig, "fig_05_irregular_scale")
