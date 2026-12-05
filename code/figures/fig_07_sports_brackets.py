"""Figure 7: public sports data with irregular schedules (app04). For every configuration whose verified attack
needs more than one step: certified lower bounds (certified budget + 1) of T2b, T4, T4+R and the verified attack
(upper bound). When lower bound = attack, the breaking radius is determined."""
import json, os, glob
from figstyle import plt, TEXTWIDTH, METHOD, GRAY, INK, grid, save, RES

A = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, "app04", "*.json")))]
rows = [a for a in A if a["attack"]["m"] and a["attack"]["m"] > 1 and a["attack"].get("rig")]
rows.sort(key=lambda a: (a["dataset"], a["G"], a["k"], a["lam"]))
assert len(rows) == 17 and all(a[k]["rig"] for a in rows for k in ("t2b_all", "t4", "t4_look1"))
fig, ax = plt.subplots(figsize=(TEXTWIDTH, 3.9))
grid(ax, "x")
labels = []
for i, a in enumerate(rows):
    y = len(rows) - 1 - i
    lo = [a["t2b_all"]["m"] + 1, a["t4"]["m"] + 1, a["t4_look1"]["m"] + 1]; up = a["attack"]["m"]
    ax.plot([min(lo), up], [y, y], color="#d0d0d0", lw=3, zorder=1, solid_capstyle="round")
    for v, mk, s in zip(lo, ("t2b", "t4", "t4r"), (70, 40, 16)):
        ax.scatter([v], [y], s=s, color=METHOD[mk][1], marker=METHOD[mk][2], edgecolor="white", linewidth=0.8, zorder=3)
    ax.scatter([up], [y], s=30, color=INK, marker="x", zorder=4, linewidth=1.2)
    reg = "MLE" if a["lam"] == 0 else "ridge"
    labels.append((y, f"{a['dataset'].upper()} G={a['G']}, k={a['k']}, {reg}"))
ax.set_yticks([y for y, _ in labels]); ax.set_yticklabels([l for _, l in labels], fontsize=8)
ax.set_xlim(0.5, 3.5); ax.set_xticks([1, 2, 3])
ax.set_xlabel("number of steps (Flip for MLB, half point for EPL)")
ax.set_ylim(-0.7, len(rows) - 0.3)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=METHOD[m][1], marker=METHOD[m][2], ls="", ms=6, label=f"{METHOD[m][0]} lower bound") for m in ("t2b", "t4", "t4r")]
h.append(Line2D([], [], color=INK, marker="x", ls="", ms=6, label="verified attack"))
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.4, 1.1), ncol=4, handletextpad=0.3, columnspacing=1.0)
save(fig, "fig_07_sports_brackets")
