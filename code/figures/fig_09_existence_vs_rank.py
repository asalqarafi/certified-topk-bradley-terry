"""Figure 9: existence radius versus ranking radius on 63 small instances (small-radii experiment). kappa_exist from the minimum
directed cut (Proposition E, exact; equal to exhaustive enumeration in 63/63); kappa_rank by exhaustive
enumeration of Flip sets with floating-point refits (numerical observation). Bubble area = number of instances."""
import json, os, collections
from figstyle import plt, TEXTWIDTH, BLUE, GRAY, INK, grid, save, RES

d = json.load(open(os.path.join(RES, "exp_small_radii_out_61.json")))
rows = d["rows"]; assert len(rows) == 63 and all(r["kappa_exist_enum"] == r["min_dicut"] for r in rows)
c = collections.Counter((r["min_dicut"], r["kappa_rank"]) for r in rows)
lt = sum(1 for r in rows if r["kappa_rank"] < r["min_dicut"]); assert lt == d["summary"]["rank_lt_exist"] == 18
fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.55, 2.6))
grid(ax, "both")
mx = max(max(k) for k in c) + 1
ax.plot([0, mx], [0, mx], color=GRAY, lw=0.8, ls="--", zorder=1)
for (x, y), n in c.items():
    sz = 12 + 14 * n
    ax.scatter([x], [y], s=sz, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    ax.annotate(str(n), (x, y), xytext=(sz ** 0.5 / 2 + 3, 0), textcoords="offset points", va="center", fontsize=8)
ax.set_xlim(0, mx); ax.set_ylim(0, mx); ax.set_xticks(range(mx + 1)); ax.set_yticks(range(mx + 1))
ax.set_xlabel(r"$\kappa_{\mathrm{exist}}$ (minimum directed cut)")
ax.set_ylabel(r"$\kappa_{\mathrm{rank}}$ (enumeration)")
ax.text(mx - 0.2, 0.3, f"below diagonal: {lt}/63", ha="right", fontsize=8)
save(fig, "fig_09_existence_vs_rank")
