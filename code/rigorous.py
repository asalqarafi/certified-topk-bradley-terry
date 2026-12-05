"""Independent rigorous verifier for STABLE / UNSTABLE outputs (BT-17).

It does NOT call the optimiser and does NOT trust any floating-point quantity of the producer. The producer's
centre theta_tilde and barrier D are only *candidates*; every inequality is re-proved here with Arb ball
arithmetic (python-flint), which returns True for a comparison only if it holds for every point of the balls.
No fixed tolerance appears anywhere: if a ball straddles 0 the answer is NOT VERIFIED.

Mathematical ingredients (all one-sided, by Rayleigh monotonicity of effective resistance in the conductances):
 V1  centre enclosure. Ridge (lam > 0): ||theta_hat - theta_tilde||_2 <= ||r||_2 / lam (lam-strong convexity).
     MLE (lam = 0): local strong convexity on a ball: if L(c_ball) - mu P >= 0 on H with
     c_ball,e = N_e sigma'(|g~_e| + sqrt2 rho) and ||r|| < mu rho / 2, the MLE exists, lies in the ball and
     ||theta_hat - theta_tilde|| <= ||r|| / mu. PSD is checked exactly (rational leading principal minors).
 T4  barrier: for lower conductances c-_e <= N_e sigma'(|g^_e| + D_e) the resistances R(c-) dominate R^-(D);
     check unit * (sum of m largest min(R_e, R_f)) <= D_e for all edges e  (Phi_m(D) <= D).
     damage: reference H_ref = L(c_ref) + lam I with any exact c_ref; rho- <= c-/c_ref, rho+ >= c+/c_ref;
     d_{ij,f} = min{ max(0, fo + kappa sqrt(Rref_ij Rref_f)), R-_ij, R-_f }; check gap_lo - unit*sum_m d > 0.
 T2b B = L(c_B) + lam I with c_B <= true conductances at theta_hat (so B <= H(theta_hat)).
 R   depth-1 branching: the verifier enumerates the first steps itself (does not trust the producer's list).
"""
from flint import arb, arb_mat, fmpq, fmpq_mat, ctx

ctx.prec = 256
SQRT2 = arb(2).sqrt()


def ex(x):
    """exact arb from a python float / int / fmpq."""
    return arb(x) if not isinstance(x, float) else arb(x)


def q(a):
    """exact rational value of an exact (zero-radius) arb endpoint."""
    m, e = a.man_exp()
    m = int(m); e = int(e)
    return fmpq(m * 2 ** e) if e >= 0 else fmpq(m, 2 ** (-e))


def up(a):
    return a.upper()


def lo(a):
    return a.lower()


def sigp(x):
    """ball for sigma'(x) = e^{-|x|} / (1 + e^{-|x|})^2 (x an arb, assumed >= 0)."""
    e = (-x).exp()
    return e / ((1 + e) * (1 + e))


def sigma(x):
    return 1 / (1 + (-x).exp())


class Inst:
    def __init__(self, N, Wm, lam, unit):
        self.n = len(N)
        self.N = [[float(v) for v in row] for row in N]
        self.Wm = [[float(v) for v in row] for row in Wm]
        self.lam = float(lam); self.unit = float(unit)
        n = self.n
        self.E = [(a, b) for a in range(n) for b in range(a + 1, n) if self.N[a][b] > 0]
        self.F = []
        for x in range(n):
            for y in range(n):
                c = self.Wm[x][y] / self.unit
                if c > 0:
                    assert c == int(c), "capacity must be an integer number of steps"
                    self.F.append((x, y, int(c)))
        for a in range(n):
            for b in range(n):
                assert self.Wm[a][b] + self.Wm[b][a] == self.N[a][b]


def hinv(n, cond, lam):
    """rigorous inverse of H = L(cond) + lam I (lam > 0) or grounded L (node 0) for lam = 0.
    cond: dict (a,b)->exact arb conductance. Returns function R(a,b) and bilinear B(u, v) on difference vectors."""
    if lam > 0:
        M = arb_mat(n, n)
        for i in range(n):
            M[i, i] = arb(lam)
        off = 0
    else:
        M = arb_mat(n - 1, n - 1)
        off = 1
    for (a, b), c in cond.items():
        for (i, j, s) in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
            if i >= off and j >= off:
                M[i - off, j - off] += s * c
    Mi = M.inv()
    def G(i, j):
        if i < off or j < off:
            return arb(0)
        return Mi[i - off, j - off]
    Gm = [[G(i, j) for j in range(n)] for i in range(n)]
    return Gm


def resist_from(Gm, a, b):
    return Gm[a][a] + Gm[b][b] - 2 * Gm[a][b]


def psd_check_exact(n, cond_q, mu):
    """exact check that L(cond) - mu (I - J/n) is PSD, i.e. L(cond) - mu I + (mu/n + 1) J is PD (leading minors > 0)."""
    M = fmpq_mat(n, n)
    for (a, b), c in cond_q.items():
        M[a, a] += c; M[b, b] += c; M[a, b] -= c; M[b, a] -= c
    for i in range(n):
        for j in range(n):
            M[i, j] += mu / n + 1 - (mu if i == j else 0)
    for k in range(1, n + 1):
        sub = fmpq_mat(k, k, [M[i, j] for i in range(k) for j in range(k)])
        if not sub.det() > 0:
            return False
    return True


def center(inst, theta, mu_hint=None):
    """V1. Returns (gt, delta_up) where gt[i][j] = exact theta_tilde_i - theta_tilde_j (arb), delta_up an exact
    upper bound of ||theta_hat - theta_tilde||_2 (theta_tilde taken modulo constants), or (None, reason)."""
    n = inst.n
    th = [arb(float(t)) for t in theta]
    gt = [[th[i] - th[j] for j in range(n)] for i in range(n)]
    r2 = arb(0)
    for i in range(n):
        s = -arb(sum(inst.Wm[i]))
        for j in range(n):
            if j != i and inst.N[i][j] > 0:
                s += inst.N[i][j] * sigma(gt[i][j])
        if inst.lam > 0:
            s += inst.lam * th[i]
        r2 += s * s
    rn = up(r2.sqrt())
    if inst.lam > 0:
        return gt, up(rn / inst.lam)
    # MLE: local strong convexity on a ball of radius rho = 4 ||r|| / mu, mu = mu_hint / 2 (exact rational)
    if mu_hint is None or mu_hint <= 0:
        return None, "no mu hint"
    mu = q(arb(float(mu_hint)) ) / 2
    rho = up(4 * rn / arb(mu))
    if rho == 0:
        rho = arb(2) ** -900
    cond_q = {}
    for a, b in inst.E:
        c = lo(inst.N[a][b] * sigp(up(abs(gt[a][b]) + SQRT2 * rho)))
        cond_q[(a, b)] = q(c)
    if not psd_check_exact(n, cond_q, mu):
        return None, "psd check failed"
    # ||r|| < mu rho / 2 holds by construction (rho = 4||r||/mu), unless r = 0 exactly, also fine.
    return gt, up(rn / arb(mu))


def gap_bounds(gt, delta, i, j):
    w = SQRT2 * delta
    return gt[i][j] - w, gt[i][j] + w     # (lower, upper) as balls; use lo() / up()


def lower_cond(inst, gt, delta, D):
    """c-_e: exact lower bounds of N_e sigma'(|g^_e| + D_e) for the true centre; D: dict edge -> float or 0."""
    w = SQRT2 * delta
    cm = {}
    for k, (a, b) in enumerate(inst.E):
        x = up(abs(gt[a][b]) + w + arb(float(D[k]) if D is not None else 0))
        cm[(a, b)] = lo(inst.N[a][b] * sigp(x))
    return cm


def upper_cond(inst, gt, delta, D):
    w = SQRT2 * delta
    cp = {}
    for k, (a, b) in enumerate(inst.E):
        x = lo(abs(gt[a][b]) - w - arb(float(D[k]) if D is not None else 0))
        if not x > 0:
            x = arb(0)
        cp[(a, b)] = up(inst.N[a][b] * sigp(x))
    return cp


def sum_top_m(vals_caps, m):
    """vals: exact arb upper endpoints (>= 0 or negative). Exact sum of the m largest with multiplicity."""
    vs = sorted(((q(v), c) for v, c in vals_caps), key=lambda t: -t[0])
    tot, left = fmpq(0), m
    for v, c in vs:
        if left <= 0 or v <= 0:
            break
        u = min(c, left); tot += u * v; left -= u
    return arb(tot)


def check_barrier(inst, gt, delta, D, m):
    """Phi_m(D) <= D rigorously. Returns (ok, Gm_minus) ."""
    cm = lower_cond(inst, gt, delta, D)
    Gm = hinv(inst.n, cm, inst.lam)
    Rfq = sorted(((q(up(resist_from(Gm, x, y))), c) for x, y, c in inst.F), key=lambda t: -t[0])
    for k, (a, b) in enumerate(inst.E):
        Re = q(up(resist_from(Gm, a, b)))
        # min(Re, .) preserves the order of the sorted list, so the m largest are the first m
        tot, left = fmpq(0), m
        for v, c in Rfq:
            if left <= 0 or v <= 0:
                break
            u = min(c, left); tot += u * min(Re, v); left -= u
        if not arb(inst.unit) * arb(tot) <= arb(float(D[k])):
            return False, None
    return True, Gm


def verify_T4(inst, S, m, theta, D, mu_hint=None, cen=None):
    n = inst.n
    if cen is None:
        cen = center(inst, theta, mu_hint)
    gt, delta = cen
    if gt is None:
        return False, "centre: " + str(delta)
    T = [j for j in range(n) if j not in S]
    ok, Gm = check_barrier(inst, gt, delta, D, m)
    if not ok:
        return False, "barrier"
    cm = lower_cond(inst, gt, delta, D); cp = upper_cond(inst, gt, delta, D)
    cref = {}
    for (a, b) in inst.E:   # exact reference conductance: midpoint of sigma'(g~) rounded to a double
        cref[(a, b)] = arb(float((inst.N[a][b] * sigp(abs(gt[a][b]))).mid()))
    rho_m = min([arb(1)] + [lo(cm[e] / cref[e]) for e in inst.E], key=lambda z: q(z))
    rho_p = max([arb(1)] + [up(cp[e] / cref[e]) for e in inst.E], key=lambda z: q(z))
    if not rho_m > 0:
        return False, "rho- not positive"
    kap = up(arb_max(1 / rho_m - 1, 1 - 1 / rho_p))
    Gr = hinv(n, cref, inst.lam)
    Rr = {}
    for x, y, c in inst.F:
        Rr[(x, y)] = resist_from(Gr, x, y)
    worst = None
    for i in S:
        for j in T:
            Rij_m = q(up(resist_from(Gm, i, j)))
            Rij_r = resist_from(Gr, i, j)
            vals = []
            for x, y, c in inst.F:
                fo = (Gr[i][x] - Gr[j][x]) - (Gr[i][y] - Gr[j][y])
                t1 = fo + kap * (Rij_r * Rr[(x, y)]).sqrt()
                t1q = q(up(t1))
                if t1q < 0:
                    t1q = fmpq(0)
                Rf_m = q(up(resist_from(Gm, x, y)))
                vals.append((min(t1q, Rij_m, Rf_m), c))
            vs = sorted(vals, key=lambda t: -t[0])
            tot, left = fmpq(0), m
            for v, c in vs:
                if left <= 0 or v <= 0:
                    break
                u = min(c, left); tot += u * v; left -= u
            gl, _ = gap_bounds(gt, delta, i, j)
            marg = gl - arb(inst.unit) * arb(tot)
            if not marg > 0:
                return False, f"damage margin not certified pair ({i},{j}) ub={float(up(marg).mid()):.3e}"
            worst = marg if worst is None or q(lo(marg)) < q(lo(worst)) else worst
    return True, float(lo(worst).mid())


def arb_max(a, b):
    """upper bound ball for max(a, b)."""
    return a if q(up(a)) >= q(up(b)) else b


def verify_T2b(inst, S, m, theta, edges_only, mu_hint=None, cen=None):
    n = inst.n
    if cen is None:
        cen = center(inst, theta, mu_hint)
    gt, delta = cen
    if gt is None:
        return False, "centre: " + str(delta)
    T = [j for j in range(n) if j not in S]
    cB = lower_cond(inst, gt, delta, None)
    GB = hinv(n, cB, inst.lam)
    if edges_only:
        pairs = inst.E
    else:
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    Cmax = max((q(up(resist_from(GB, a, b))) for a, b in pairs))
    C = up(arb(Cmax).sqrt())
    A = sum_top_m([(up(resist_from(GB, x, y).sqrt()), c) for x, y, c in inst.F], m) * arb(inst.unit)
    CA = up(C * A)
    if not CA < 1:
        return False, "CA >= 1"
    Fm = up(-(1 - CA).log() / C)
    for i in S:
        for j in T:
            gl, _ = gap_bounds(gt, delta, i, j)
            if not gl - up(resist_from(GB, i, j).sqrt()) * Fm > 0:
                return False, f"T2b pair ({i},{j})"
    return True, "ok"


def verify_gap(inst, S, theta, mu_hint=None, sign=+1, cen=None):
    """sign=+1: all boundary gaps certainly > 0. sign=-1: some boundary gap certainly < 0 (UNSTABLE witness).
    For sign=-1 also accepts an exactly verified tie only through the separate exact route (not here)."""
    n = inst.n
    if cen is None:
        cen = center(inst, theta, mu_hint)
    gt, delta = cen
    if gt is None:
        return False, "centre: " + str(delta)
    T = [j for j in range(n) if j not in S]
    if sign > 0:
        for i in S:
            for j in T:
                gl, _ = gap_bounds(gt, delta, i, j)
                if not gl > 0:
                    return False, f"gap ({i},{j}) not certainly positive"
        return True, "ok"
    for i in S:
        for j in T:
            _, gu = gap_bounds(gt, delta, i, j)
            if gu < 0:
                return True, f"pair ({i},{j}) certainly reversed"
    return False, "no pair certainly reversed (tie or near tie)"


def verify_look1(inst, S, m, theta, children, mu_hint=None, child_mu=None):
    """Proposition R depth 1. children: dict 'x,y' -> {'theta':..., 'D': list or None, 'mu': float}."""
    ok, why = verify_gap(inst, S, theta, mu_hint, +1)
    if not ok:
        return False, "root " + why
    n = inst.n
    for x, y, c in inst.F:
        key = f"{x},{y}"
        if key not in children:
            return False, f"missing child {key}"
        ch = children[key]
        Wm2 = [row[:] for row in inst.Wm]
        Wm2[x][y] -= inst.unit; Wm2[y][x] += inst.unit
        sub = Inst(inst.N, Wm2, inst.lam, inst.unit)
        if m - 1 == 0:
            ok, why = verify_gap(sub, S, ch["theta"], ch.get("mu"), +1)
        else:
            ok, why = verify_T4(sub, S, m - 1, ch["theta"], ch["D"], ch.get("mu"))
        if not ok:
            return False, f"child {key}: {why}"
    return True, "ok"
