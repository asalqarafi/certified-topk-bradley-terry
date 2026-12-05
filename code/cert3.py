"""Certificate producer v3 (floating point). Same mathematics as cert2.py (Theorem T4: edge barriers,
electrical transfer, second-order damage; Proposition R: first-step branching) but it RETURNS the objects
that an independent verifier (rigorous.py) needs: the centre estimate theta_tilde and the barrier vector D.
Nothing produced here is trusted: every STABLE claim is re-checked by rigorous.py in ball arithmetic.

Notes on T4a: min{R_e, R_f, sqrt(R_e R_f)} = min{R_e, R_f}, so the geometric-mean term is redundant.
Steps: one step moves `unit` wins from x to y (unit = 1: Flip of a binary result; unit = 1/2: half point).
Items: ordered pairs (x, y) with capacity Wm[x, y] / unit steps.
"""
import numpy as np
from scipy.special import expit
from bt import fit, laplacian, mle_exists


def mu_hint(N, th):
    """float estimate of lambda_2 of the Fisher Laplacian at th (only a hint for the rigorous verifier)."""
    return float(np.linalg.eigvalsh(laplacian(N, th))[1])

TIE_EPS = 1e-9


def sp(x):
    s = expit(x)
    return s * (1 - s)


def edges(N):
    n = N.shape[0]
    return [(a, b) for a in range(n) for b in range(a + 1, n) if N[a, b] > 0]


def items(Wm, unit):
    n = Wm.shape[0]
    out = []
    for x in range(n):
        for y in range(n):
            c = Wm[x, y] / unit
            if c > 1e-12:
                assert abs(c - round(c)) < 1e-9
                out.append((x, y, int(round(c))))
    return out


def resist_mat(C, lam):
    """effective resistance matrix of conductance matrix C (+ lam I), via grounded inverse for lam = 0."""
    n = C.shape[0]
    L = np.diag(C.sum(1)) - C
    if lam > 0:
        Hi = np.linalg.inv(L + lam * np.eye(n))
    else:
        Hi = np.zeros((n, n)); Hi[1:, 1:] = np.linalg.inv(L[1:, 1:])
    d = np.diag(Hi)
    return d[:, None] + d[None, :] - 2 * Hi, Hi


def topm_rows(K, caps, m):
    """row-wise max sum of m items with multiplicities caps (values <= 0 ignored)."""
    order = np.argsort(-K, axis=1)
    Ks = np.take_along_axis(K, order, axis=1)
    cs = caps[order]
    before = np.cumsum(cs, axis=1) - cs
    take = np.clip(m - before, 0, cs)
    return (np.maximum(Ks, 0) * take).sum(1)


def phi(N, G, D, E, F, m, lam, unit):
    """Phi_m(D)_e = unit * (sum of m largest min(R-_e, R-_f)) for e in E."""
    n = N.shape[0]
    Dm = np.zeros((n, n))
    for k, (a, b) in enumerate(E):
        Dm[a, b] = Dm[b, a] = D[k]
    Cm = N * sp(np.abs(G) + Dm)
    Rm, _ = resist_mat(Cm, lam)
    Re = np.array([Rm[a, b] for a, b in E])
    Rf = np.array([Rm[x, y] for x, y, _ in F])
    caps = np.array([c for _, _, c in F])
    K = np.minimum(Re[:, None], Rf[None, :])
    return unit * topm_rows(K, caps, m), Rm


def barrier_up(N, th, E, F, m, lam, unit, iters=400):
    """Kleene iteration from 0 (least fixed point if a supersolution exists); returns inflated D or None."""
    G = th[:, None] - th[None, :]
    D = np.zeros(len(E))
    for it in range(iters):
        Dn, Rm = phi(N, G, D, E, F, m, lam, unit)
        if lam == 0 and not np.all(np.isfinite(Rm)):
            return None, it
        if np.all(Dn <= D * (1 + 1e-13) + 1e-15):
            Di = D * (1 + 1e-6) + 1e-9
            Dc, _ = phi(N, G, Di, E, F, m, lam, unit)
            return (Di if np.all(Dc <= Di) else None), it
        D = np.maximum(D, Dn)
        if D.max() > 30:
            return None, it
    return None, iters


def barrier_down(N, th, E, F, m, lam, unit, iters=400, tol=1e-12):
    """BT-18: ridge only. Start at the explicit supersolution D = 2 m unit / lam; every iterate of Phi is again a
    supersolution (monotonicity). Returns (iterates list summary, final D slightly inflated)."""
    assert lam > 0
    G = th[:, None] - th[None, :]
    D = np.full(len(E), 2.0 * m * unit / lam)
    hist = [float(D.max())]
    for it in range(iters):
        Dn, _ = phi(N, G, D, E, F, m, lam, unit)
        assert np.all(Dn <= D * (1 + 1e-12) + 1e-15), "downward iterate increased (theory violated?)"
        done = np.max(D - Dn) <= tol * max(1.0, D.max())
        D = np.minimum(D, Dn)
        hist.append(float(D.max()))
        if done:
            break
    return D * (1 + 1e-9) + 1e-12, it + 1, hist


def damage_margin(N, Wm, th, S, E, D, F, m, lam, unit):
    """D2/D3: min over boundary pairs of gap - unit * (sum of m largest certified damages)."""
    n = N.shape[0]
    G = th[:, None] - th[None, :]
    Dm = np.zeros((n, n))
    for k, (a, b) in enumerate(E):
        Dm[a, b] = Dm[b, a] = D[k]
    Cm = N * sp(np.abs(G) + Dm); Cp = N * sp(np.maximum(0, np.abs(G) - Dm)); Ch = N * sp(G)
    mask = N > 0
    rho_m = min(1.0, (Cm[mask] / Ch[mask]).min()); rho_p = max(1.0, (Cp[mask] / Ch[mask]).max())
    kap = max(1 / rho_m - 1, 1 - 1 / rho_p)
    Rm, _ = resist_mat(Cm, lam)
    Rh, Hh = resist_mat(Ch, lam)
    T = [j for j in range(n) if j not in S]
    xs = np.array([x for x, _, _ in F]); ys = np.array([y for _, y, _ in F]); caps = np.array([c for _, _, c in F])
    worst = np.inf
    for i in S:
        for j in T:
            v = Hh[i] - Hh[j]
            fo = v[xs] - v[ys]
            t1 = np.maximum(0, fo + kap * np.sqrt(Rh[i, j] * Rh[xs, ys]))
            d = np.minimum(t1, np.minimum(Rm[i, j], Rm[xs, ys]))
            dam = unit * topm_rows(d[None, :], caps, m)[0]
            worst = min(worst, G[i, j] - dam)
    return worst


def fit_center(N, Wm, lam):
    return fit(N, Wm.sum(1), tol=1e-13, lam=lam)


def certify_T4(N, Wm, S, m, lam, unit, mode="up"):
    """returns (ok, theta, D, info)."""
    th = fit_center(N, Wm, lam)
    E = edges(N); F = items(Wm, unit)
    if mode == "up":
        D, it = barrier_up(N, th, E, F, m, lam, unit)
        info = {"iters": it}
    else:
        D, it, hist = barrier_down(N, th, E, F, m, lam, unit)
        info = {"iters": it, "hist_max": hist}
    if D is None:
        return False, th, None, info
    w = damage_margin(N, Wm, th, S, E, D, F, m, lam, unit)
    info["margin"] = float(w)
    return bool(w > TIE_EPS), th, D, info


def certify_look1(N, Wm, S, m, lam, unit):
    """Proposition R, depth 1: root margin, then every first step applied exactly and T4 with budget m-1
    (or the exact margin when m-1 = 0). Returns (ok, root theta, children dict)."""
    th = fit_center(N, Wm, lam)
    n = N.shape[0]
    T = [j for j in range(n) if j not in S]
    if min(th[i] - th[j] for i in S for j in T) <= TIE_EPS:
        return False, th, {}
    ch = {}
    for x, y, _ in items(Wm, unit):
        W2 = Wm.copy(); W2[x, y] -= unit; W2[y, x] += unit
        if lam == 0 and not mle_exists(W2):
            return False, th, ch
        if m - 1 == 0:
            t2 = fit_center(N, W2, lam)
            if min(t2[i] - t2[j] for i in S for j in T) <= TIE_EPS:
                return False, th, ch
            ch[f"{x},{y}"] = {"theta": t2.tolist(), "D": None, "mu": mu_hint(N, t2) if lam == 0 else None}
        else:
            ok, t2, D2, _ = certify_T4(N, W2, S, m - 1, lam, unit)
            if not ok:
                return False, th, ch
            ch[f"{x},{y}"] = {"theta": t2.tolist(), "D": D2.tolist(), "mu": mu_hint(N, t2) if lam == 0 else None}
    return True, th, ch


def max_certified(fn, mmax=60):
    """largest m with fn(m) ok, scanning upward (stop at first failure). Returns (m, payload at m)."""
    best, pay = 0, None
    for m in range(1, mmax + 1):
        r = fn(m)
        if not r[0]:
            break
        best, pay = m, r
    return best, pay
