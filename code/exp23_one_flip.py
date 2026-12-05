"""BT-23: exact one-Flip counterexample to first-order (influence) certification, three players, MLE exists.
Players A=0, B=1, C=2. A-B: 10 games, B wins 2; A-C: 90 games, C wins 10; B-C: no games (star).
Star => the MLE is explicit: theta_B - theta_A = logit(w_BA/10), theta_C - theta_A = logit(w_CA/90).
S = {A, B} (top-2). Boundary gaps: B-C and A-C. Checks in exact/closed form and with the rigorous verifier."""
import json
from fractions import Fraction as Fr
import numpy as np
import mpmath as mp
import rigorous as rg
from bt import fit, mle_exists, laplacian, resist
mp.mp.dps = 50
lg = lambda p: mp.log(p / (1 - p))
N = np.array([[0, 10, 90], [10, 0, 0], [90, 0, 0]], float)
Wm = np.array([[0, 8, 80], [2, 0, 0], [10, 0, 0]], float)          # Wm[i,j] = wins of i over j
out = {"N": N.tolist(), "Wm": Wm.tolist(), "S": [0, 1]}
gapBC = lg(mp.mpf(2) / 10) - lg(mp.mpf(10) / 90); gapAC = -lg(mp.mpf(10) / 90)
out["gap_BC_exact"] = "log 2"; assert abs(gapBC - mp.log(2)) < mp.mpf(10) ** -45
# first-order damage of every single Flip on every boundary gap (Laplacian at the MLE; star => exact closed form)
# Flip x's win over y: dW = e_y - e_x. In the star, d(theta_B - theta_A)/dW_B = 1/(N_AB p(1-p)), p = 2/10, etc.
cAB = 10 * mp.mpf(2) / 10 * (1 - mp.mpf(2) / 10); cAC = 90 * mp.mpf(10) / 90 * (1 - mp.mpf(10) / 90)
fo = {}
# effect on (theta_B - theta_C) of moving one win: B->A (B loses a win to A): -1/cAB ; A->B: +1/cAB ; C->A: -(-1/cAC)=+1/cAC ; A->C: -1/cAC
fo["B_beats_A -> A_beats_B"] = (-1 / cAB, 0)                       # (on B-C, on A-C)
fo["A_beats_B -> B_beats_A"] = (+1 / cAB, 0)
fo["C_beats_A -> A_beats_C"] = (+1 / cAC, +1 / cAC)
fo["A_beats_C -> C_beats_A"] = (-1 / cAC, -1 / cAC)
worst = min(min(gapBC + a, gapAC + b) for a, b in fo.values())
out["first_order_worst_margin_one_flip"] = float(worst)
out["first_order_damage_B_to_A"] = float(1 / cAB)
assert worst > 0 and abs(1 / cAB - mp.mpf("0.625")) < mp.mpf(10) ** -45
# exact refit after the Flip B_beats_A -> A_beats_B
Wm2 = Wm.copy(); Wm2[1, 0] -= 1; Wm2[0, 1] += 1
gap2 = lg(mp.mpf(1) / 10) - lg(mp.mpf(10) / 90)
out["gap_BC_after_flip_exact"] = "logit(1/10) - logit(1/9) = log(1/9) - log(1/8) = log(8/9)"
assert abs(gap2 - mp.log(mp.mpf(8) / 9)) < mp.mpf(10) ** -45
out["gap_BC_after_flip"] = float(gap2)
assert mle_exists(Wm) and mle_exists(Wm2)
# rigorous verifier on the refit (independent of the closed form)
for W_, sign, key in ((Wm, +1, "original_topk_certified"), (Wm2, -1, "flipped_gap_certainly_negative")):
    th = fit(N, W_.sum(1), tol=1e-13)
    mu = float(np.linalg.eigvalsh(laplacian(N, th))[1])
    ok, why = rg.verify_gap(rg.Inst(N.tolist(), W_.tolist(), 0.0, 1.0), [0, 1], th.tolist(), mu, sign)
    out[key] = [bool(ok), why]; assert ok
print(json.dumps(out, indent=1))
json.dump(out, open("exp23_out.json", "w"), indent=1)
