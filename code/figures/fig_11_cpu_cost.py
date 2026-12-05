"""Figure 11: CPU seconds per instance (process time, one core) against the number of games, for
T2b, T4, T4+R (search for the largest certified budget) and the greedy attack; exp18 and exp19 (440 instances)."""
import json, os, glob
import numpy as np
from figstyle import plt, TEXTWIDTH, METHOD, INK, GRAY, grid, save, RES

R = [json.loads(l) for f in sorted(glob.glob(os.path.join(RES, "exp18", "*.jsonl")) + glob.glob(os.path.join(RES, "exp19", "*.jsonl"))) for l in open(f)]
fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.7, 2.6))
grid(ax, "both")
for k, mk in (("t2b_all", "t2b"), ("t4", "t4"), ("t4_look1", "t4r"), ("attack", "attack")):
    g = [r["games"] for r in R]; c = [r[k]["cpu"] for r in R]; assert min(c) > 0
    ax.scatter(g, c, s=7 if mk != "attack" else 9, color=METHOD[mk][1], marker=METHOD[mk][2], alpha=0.7,
               linewidth=0.8 if mk == "attack" else 0.3, edgecolor="white" if mk != "attack" else None, label=METHOD[mk][0], zorder=3)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("games in the instance"); ax.set_ylabel("CPU seconds")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=4, handletextpad=0.2, markerscale=1.6)
save(fig, "fig_11_cpu_cost")
