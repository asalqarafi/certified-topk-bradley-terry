"""Figure 4: BT-14 benchmark (200 instances), rigorously re-verified (BT-17). Number of instances whose breaking
radius is determined exactly (rigorous certificate m with m+1 = verified attack), all and nontrivial."""
import json, os
import numpy as np
from figstyle import plt, TEXTWIDTH, METHOD, INK, grid, save, panel, RES

S = json.load(open(os.path.join(RES, "summary_bt17_20.json")))["bt14_replay"]
keys = [("t2b_edges", "t2b"), ("t4", "t4"), ("t4_look1", "t4r")]
expect = {"0.0": {"t2b_edges": (60, 3), "t4": (65, 8), "t4_look1": (71, 14)},
          "0.5": {"t2b_edges": (52, 2), "t4": (60, 10), "t4_look1": (82, 32)}}
fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4), sharey=True)
for ax, (lam, title) in zip(axes, (("0.0", "MLE"), ("0.5", r"ridge $\lambda=0.5$"))):
    b = S[lam]; grid(ax)
    for gi, (field, lab) in enumerate((("decided", "all 100"), ("decided_nontrivial", f"nontrivial {b['nontrivial']}"))):
        for mi, (k, mk) in enumerate(keys):
            v = b[k][field]; assert v == expect[lam][k][gi]
            assert b[k]["claims"] == b[k]["rig_verified"]
            x = gi * 4 + mi
            ax.bar(x, v, width=0.8, color=METHOD[mk][1], edgecolor="white", linewidth=1.0, zorder=2,
                   hatch=["", "///", ".."][mi])
            ax.text(x, v + 1.5, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks([1, 5]); ax.set_xticklabels(["all instances", "nontrivial (radius > 1)"])
    ax.set_title(title, fontsize=9); ax.set_ylim(0, 100)
axes[0].set_ylabel("instances decided exactly")
from matplotlib.patches import Patch
h = [Patch(facecolor=METHOD[mk][1], hatch=["", "///", ".."][i], edgecolor="white", label=METHOD[mk][0]) for i, (_, mk) in enumerate(keys)]
fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3)
save(fig, "fig_04_bt14_decided")
