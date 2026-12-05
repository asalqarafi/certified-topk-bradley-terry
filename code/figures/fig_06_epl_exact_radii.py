"""Figure 6: Premier League 2023-24 full season (balanced double round robin, draws = half wins).
Totals in half points; by T3a the BT order is this order. Exact radii from the half-point model (exp20)."""
import json, os
from figstyle import plt, TEXTWIDTH, BLUE, GRAY, INK, LIGHT, grid, save, RES

e = json.load(open(os.path.join(RES, "exp20_out.json")))
tot = e["totals_halfpoints"]; teams = list(tot.keys()); vals = [tot[t] for t in teams]
assert vals == sorted(vals, reverse=True) and vals[0] == 63 and vals[1] == 61
rad = {r["k"]: (r["le"]["kappa"], r["lt"]["kappa"]) for r in e["rows"]}
assert rad == {1: (1, 2), 4: (1, 2), 17: (5, 6)}
fig, ax = plt.subplots(figsize=(TEXTWIDTH, 3.6))
y = list(range(len(teams)))[::-1]
ax.barh(y, vals, height=0.72, color=BLUE, edgecolor="white", linewidth=1.0, zorder=2)
for yi, v in zip(y, vals):
    ax.text(v + 0.8, yi, str(v), va="center", fontsize=8)
ax.set_yticks(y); ax.set_yticklabels(teams, fontsize=8)
grid(ax, "x"); ax.set_xlim(0, 70)
ax.set_xlabel("total in half points ($2W_i$)")
for k in (1, 4, 17):
    yb = len(teams) - k - 0.5
    ax.axhline(yb, color=GRAY, lw=0.8, ls="--", zorder=1)
    gap = vals[k - 1] - vals[k]
    le, lt = rad[k]
    lab = {1: "top-1", 4: "top-4", 17: "bottom-3 (top-17)"}[k]
    ax.annotate(f"{lab}, gap {gap}\n$\\kappa_\\leq={le}$, $\\kappa_<={lt}$", xy=(1.0, yb), xycoords=("axes fraction", "data"),
                xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=8, annotation_clip=False)
ax.set_ylim(-0.6, len(teams) - 0.4)
fig.subplots_adjust(right=0.74)
save(fig, "fig_06_epl_exact_radii")
