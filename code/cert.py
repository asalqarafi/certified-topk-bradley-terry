"""Certified lower bound on the number of result flips needed to break top-k (MLE BT, no ridge).

Box-invariance certificate (preliminary version, superseded by the edge-barrier certificate):
  For delta > 0 let c^-_ab(delta) = N_ab * sigma'(|th_a - th_b| + 2 delta)  (min conductance on the box
  |theta_c - th_c| <= delta) and R^-(delta) the effective resistances of the network with conductances c^-.
  Rayleigh monotonicity: R_ab(theta) <= R^-_ab(delta) on the box.
  Maximum principle: one unit flip (a->b) moves every theta_c by at most R_ab(theta) (sum-zero normalisation)
  and changes any gap th_i - th_j by at most R_ab(theta).
  If m * max_{flip types} R^-_ab(delta) <= delta, the box is invariant for any m flips (first-exit argument),
  and every gap th_i - th_j (i in S, j notin S) decreases by at most the sum of the m largest per-flip bounds
  (multiplicity = available wins of each type).
Certified: the smallest m whose bound can reach a non-positive margin, or the first m at which the box
fixed point fails (then 'undecided beyond m').
"""
import numpy as np
from scipy.special import expit
from bt import fit, resist


def sigp(x):
    s = expit(x)
    return s * (1 - s)


def resist_lower_cond(N, th, delta):
    D = np.abs(th[:, None] - th[None, :]) + 2 * delta
    C = N * sigp(D)
    L = np.diag(C.sum(1)) - C
    R, _ = resist(L)
    return R


def certified_lb(N, Wm, S, mmax=200, pair_specific=True):
    """Return (m_lb, reason): every flip set of size < m_lb keeps S as the exact top-k (strict)."""
    n = N.shape[0]
    th = fit(N, Wm.sum(1), tol=1e-12)
    T = [j for j in range(n) if j not in S]
    gap = min(th[i] - th[j] for i in S for j in T)
    types = [(a, b) for a in range(n) for b in range(n) if Wm[a, b] > 0]
    for m in range(1, mmax + 1):
        # smallest invariant delta for m flips: first delta on an increasing grid with m*maxR(delta) <= delta
        # (grid capped at 10 to avoid conductance underflow, where pinv of a ~zero Laplacian returns 0)
        ok = None
        for mid in np.geomspace(1e-4, 10.0, 400):
            R = resist_lower_cond(N, th, mid)
            if m * max(R[a, b] for a, b in types) <= mid:
                ok = (mid, R)
                break
        if ok is None:
            return m, "box-fixed-point-fails"
        delta, R = ok
        if pair_specific:
            worst = np.inf
            for i in S:
                for j in T:
                    # per-flip damage bound on gap (i,j): min(R_ab, sqrt(R_ij R_ab))  (max principle; Cauchy-Schwarz in L^+)
                    effs = sorted((min(R[a, b], np.sqrt(R[i, j] * R[a, b])) for a, b in types
                                   for _ in range(int(np.ceil(Wm[a, b])))), reverse=True)[:m]
                    worst = min(worst, th[i] - th[j] - sum(effs))
        else:
            effs = sorted((R[a, b] for a, b in types for _ in range(int(np.ceil(Wm[a, b])))), reverse=True)[:m]
            worst = gap - sum(effs)
        if worst <= 0:
            return m, "bound-reaches-zero"
    return mmax + 1, "mmax"
