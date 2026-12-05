"""Certificate v2 (coordinator draft): certified lower bound on the number of result flips that can break
the top-k set S of the BT MLE. Fractional flips allowed (so it also covers l_inf/L1-type relaxations).

Ingredients (all to be proven in the paper):
 (a) path: theta(t) = MLE(W0 + t dW), d theta/dt = L(theta)^+ dW, dW = sum_f f_ab (e_b - e_a).
 (b) per-edge displacement bounds D_ab on |Delta(theta_a - theta_b)| for edges with games, giving conductance
     bounds c-_ab = N_ab s'(|g_ab| + D_ab) <= c_ab <= c+_ab = N_ab s'(max(0, |g_ab| - D_ab)), s' = logistic'.
 (c) Loewner: L(c-) <= L(c) <= L(c+) => effective resistances R(theta) <= R- := R(c-) (Rayleigh).
 (d) transfer bound: |(e_x - e_y)^T L^+ (e_b - e_a)| <= min(R_xy, R_ab, sqrt(R_xy R_ab)).
 (e) Phi(D)_ab = max over admissible flows of sum_f f * min(R-_ab, R-_f, sqrt(R-_ab R-_f)); invariant if Phi(D) <= D.
 (f) damage to gap (i,j) per unit flip f: min( first-order effect + kappa*sqrt(Rhat_ij Rhat_f), R-_ij, R-_f,
     sqrt(R-_ij R-_f) ), kappa = max(1/rho- - 1, 1 - 1/rho+), rho-+ = min/max conductance ratios to c-hat.
Returns the largest m such that every admissible flip set of total size <= m keeps S strictly on top
(and keeps the MLE existing).
"""
import numpy as np
from scipy.special import expit
from bt import fit, laplacian, resist

TIE_EPS = 1e-9   # margins in [-TIE_EPS, TIE_EPS] are never certified (exact ties are breaks under the <=0 semantics)


def sp(x):
    s = expit(x)
    return s * (1 - s)


def _topm(vals_caps, m):
    """max sum of fractional flow with unit-weight items: greedy by value; vals_caps = list of (value, cap)."""
    tot, left = 0.0, m
    for v, c in sorted(vals_caps, key=lambda t: -t[0]):
        if left <= 0 or v <= 0:
            break
        u = min(c, left); tot += u * v; left -= u
    return tot


def certify(N, Wm, S, m, iters=200, lam=0.0, unit=1.0):
    """m = number of steps; each step moves `unit` wins from a to b (unit=0.5: win->draw or draw->loss)."""
    n = N.shape[0]
    th = fit(N, Wm.sum(1), tol=1e-12, lam=lam)
    G = th[:, None] - th[None, :]
    E = [(a, b) for a in range(n) for b in range(a + 1, n) if N[a, b] > 0]
    F = [(a, b, float(Wm[a, b]) / unit) for a in range(n) for b in range(n) if Wm[a, b] > 0]   # flip a's win over b
    Lh = laplacian(N, th); Rh, Lhp = resist(Lh, lam)
    D = np.zeros((n, n))
    for _ in range(iters):
        Cm = N * sp(np.abs(G) + D)
        Lm = np.diag(Cm.sum(1)) - Cm
        if lam == 0 and np.linalg.matrix_rank(Lm, tol=1e-12) < n - 1:
            return False, "disconnected"
        Rm, _ = resist(Lm, lam)
        Dn = np.zeros((n, n))
        for a, b in E:
            val = unit * _topm([(min(Rm[a, b], Rm[x, y], np.sqrt(Rm[a, b] * Rm[x, y])), c) for x, y, c in F], m)
            Dn[a, b] = Dn[b, a] = val
        if np.all(Dn <= D + 1e-12):
            # strict check of the barrier inequality Phi_m(D) <= D on a slightly inflated D (no tolerance)
            D = D * (1 + 1e-6) + 1e-9
            Cm = N * sp(np.abs(G) + D); Lm = np.diag(Cm.sum(1)) - Cm; Rm, _ = resist(Lm, lam)
            for a, b in E:
                val = unit * _topm([(min(Rm[a, b], Rm[x, y], np.sqrt(Rm[a, b] * Rm[x, y])), c) for x, y, c in F], m)
                if val > D[a, b]:
                    return False, "barrier-check-failed"
            break
        D = np.maximum(D, Dn)
        if D.max() > 30:
            return False, "no-fixed-point"
    else:
        return False, "no-convergence"
    Cm = N * sp(np.abs(G) + D); Cp = N * sp(np.maximum(0, np.abs(G) - D)); Ch = N * sp(G)
    mask = N > 0
    rho_m = (Cm[mask] / Ch[mask]).min(); rho_p = (Cp[mask] / Ch[mask]).max()
    kappa = max(1 / rho_m - 1, 1 - 1 / rho_p)
    Lm = np.diag(Cm.sum(1)) - Cm; Rm, _ = resist(Lm, lam)
    T = [j for j in range(n) if j not in S]
    worst = np.inf
    for i in S:
        for j in T:
            v = Lhp[i] - Lhp[j]          # first-order potential for pair (i,j)
            items = []
            for x, y, c in F:            # flip x's win over y: dW = e_y - e_x ; first-order change v_y - v_x
                fo = v[x] - v[y]         # first-order damage
                bnd = min(fo + kappa * np.sqrt(Rh[i, j] * Rh[x, y]), Rm[i, j], Rm[x, y], np.sqrt(Rm[i, j] * Rm[x, y]))
                items.append((bnd, c))
            worst = min(worst, th[i] - th[j] - unit * _topm(items, m))
    return worst > TIE_EPS, float(worst)


def certified_m(N, Wm, S, mmax=60, lam=0.0, unit=1.0):
    """largest m in [0, mmax] certified (binary search is not valid in general; scan upward)."""
    best = 0
    for m in range(1, mmax + 1):
        ok, _ = certify(N, Wm, S, m, lam=lam, unit=unit)
        if not ok:
            break
        best = m
    return best


def certify_lookahead(N, Wm, S, m, lam=0.0, unit=1.0, depth=1):
    """Sound refinement: S survives every m-step set iff for every first step f (applied exactly), S survives
    every (m-1)-step set from Wm+f. Branch `depth` levels exactly, then fall back to certify()."""
    from bt import margin as _margin
    if m == 0:
        return _margin(fit(N, Wm.sum(1), lam=lam, tol=1e-12), S) > TIE_EPS
    if depth == 0:
        return bool(certify(N, Wm, S, m, lam=lam, unit=unit)[0])
    n = N.shape[0]
    for a in range(n):
        for b in range(n):
            if Wm[a, b] < unit - 1e-12:
                continue
            W2 = Wm.copy(); W2[a, b] -= unit; W2[b, a] += unit
            if lam == 0:
                from bt import mle_exists
                if not mle_exists(W2):
                    return False
            if not certify_lookahead(N, W2, S, m - 1, lam, unit, depth - 1):
                return False
    return True


def certified_m_lookahead(N, Wm, S, mmax=60, lam=0.0, unit=1.0, depth=1):
    best = 0
    for m in range(1, mmax + 1):
        if not certify_lookahead(N, Wm, S, m, lam, unit, depth):
            break
        best = m
    return best
