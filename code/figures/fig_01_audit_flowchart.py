"""Figure 1: the audit procedure (Algorithm 1) as a flowchart; transcription of the algorithm, no data.
Box sizes are computed from the rendered text extents plus a uniform inner margin; arrows are orthogonal."""
from figstyle import plt, TEXTWIDTH, BLUE, ORANGE, INK, GRAY, save
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(TEXTWIDTH, 4.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 86); ax.axis("off")
r = fig.canvas.get_renderer()


def box(x, y, text, ec=GRAY, bold=False):
    t = ax.text(x, y, text, ha="center", va="center", fontsize=8, zorder=3, weight="bold" if bold else "normal",
                linespacing=1.35)
    bb = t.get_window_extent(renderer=r).transformed(ax.data_transform if False else ax.transData.inverted())
    w, h = bb.width + 4.0, bb.height + 3.0
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                fc="white", ec=ec, lw=1.0, zorder=2))
    return dict(x=x, y=y, l=x - w / 2, r=x + w / 2, t=y + h / 2, b=y - h / 2)


def path(pts, label=None, lpos=None, ha="left"):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys, color=GRAY, lw=0.9, zorder=1)
    ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.9, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*lpos, label, fontsize=8, color=INK, ha=ha, va="center")


X = 34
b1 = box(X, 81, "input: data $(N,w)$, set $S$, budget $m$, step $u$, $\\lambda\\geq0$")
b2 = box(X, 67.5, "verified centre enclosure;\n$\\kappa_{\\mathrm{exist}}$ by a minimum directed cut")
b3 = box(X, 52.5, "root: T2b; T4 barrier $\\Phi_m(D)\\leq D$\nand damage test")
b4 = box(X, 37, "T4+R: branch on every first step;\nT4 with budget $m-1$ at every child")
b5 = box(X, 21.5, "attack: explicit step set, refit,\nsign of the gap verified")
s3 = box(X, 5.5, "UNDECIDED", bold=True)
s1 = box(88, 52.5, "STABLE", ec=BLUE, bold=True)
s2 = box(88, 21.5, "UNSTABLE", ec=ORANGE, bold=True)
for a, b in ((b1, b2), (b2, b3)):
    path([(X, a["b"]), (X, b["t"])])
path([(X, b3["b"]), (X, b4["t"])], "not certified", (X + 1.5, (b3["b"] + b4["t"]) / 2))
path([(X, b4["b"]), (X, b5["t"])], "some child not certified", (X + 1.5, (b4["b"] + b5["t"]) / 2))
path([(X, b5["b"]), (X, s3["t"])], "otherwise", (X + 1.5, (b5["b"] + s3["t"]) / 2))
path([(b3["r"], 52.5), (s1["l"], 52.5)], "all certified", ((b3["r"] + s1["l"]) / 2, 54.8), ha="center")
path([(b4["r"], 37), (88, 37), (88, s1["b"])], "all children certified", ((b4["r"] + 86) / 2, 39.3), ha="center")
path([(b5["r"], 21.5), (s2["l"], 21.5)], "gap $<0$ certified", ((b5["r"] + s2["l"]) / 2, 23.8), ha="center")
save(fig, "fig_01_audit_flowchart")
