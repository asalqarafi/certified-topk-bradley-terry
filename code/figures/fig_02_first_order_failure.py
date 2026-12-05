"""Figure 2: counterexample C2 (proved). Star design: A-B 10 games (B wins 2), A-C 90 games (C wins 10).
In a star the MLE is explicit: theta_B - theta_A = logit(w_B/10), theta_C - theta_A = logit(w_C/90).
Path: move t in [0,1] of one of B's wins to A; exact gap B-C versus its first-order (influence) prediction."""
import numpy as np
from figstyle import plt, TEXTWIDTH, BLUE, ORANGE, INK, GRAY, grid, save

logit = lambda p: np.log(p / (1 - p))
t = np.linspace(0, 1, 201)
exact = logit((2 - t) / 10) - logit(10 / 90)
g0 = logit(0.2) - logit(1 / 9)
slope = -(1 / 10) / (0.2 * 0.8)                  # d/dt logit((2-t)/10) at t = 0
fo = g0 + slope * t
assert abs(g0 - np.log(2)) < 1e-12 and abs(slope + 0.625) < 1e-12
assert abs(exact[-1] - (logit(0.1) - logit(1 / 9))) < 1e-12 and abs(exact[-1] + 0.11778303565638346) < 1e-12

fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.62, 2.3))
grid(ax)
ax.axhline(0, color=GRAY, lw=0.8)
ax.plot(t, fo, color=ORANGE, ls="--", label="first-order prediction")
ax.plot(t, exact, color=BLUE, label="exact refit (closed form)")
ax.plot([1], [fo[-1]], marker="s", color=ORANGE, ms=5, clip_on=False)
ax.plot([1], [exact[-1]], marker="o", color=BLUE, ms=5, clip_on=False)
ax.annotate(f"{fo[-1]:.3f}", (1, fo[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
ax.annotate(f"{exact[-1]:.3f}", (1, exact[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
ax.annotate(r"$\log 2$", (0, g0), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=8)
ax.set_xlim(0, 1); ax.set_ylim(-0.2, 0.8)
ax.set_xlabel("fraction $t$ of one win of B moved to A")
ax.set_ylabel(r"gap $\hat\theta_B-\hat\theta_C$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, handlelength=2.2)
save(fig, "fig_02_first_order_failure")
