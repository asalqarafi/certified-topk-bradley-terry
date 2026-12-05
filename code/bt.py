"""Core Bradley-Terry utilities for P121 (certified top-k).

Data: N[i,j] = games between i and j (symmetric), Wm[i,j] = wins of i over j (Wm + Wm.T = N).
Parameters are identified by sum(theta) = 0.
"""
import numpy as np
from scipy.special import expit


def mle_exists(Wm):
    """Ford (1957): MLE exists iff the directed win graph (i->j if i beat j at least once, fractional allowed) is strongly connected."""
    from scipy.sparse.csgraph import connected_components
    nc, _ = connected_components((np.asarray(Wm) > 0).astype(int), directed=True, connection="strong")
    return nc == 1


def mle_exists_W(N, W, tol=1e-9):
    """Existence via totals: for every proper nonempty T, e(T) < sum_T W < e(T) + cut(T) (and N connected).
    Exponential in n; for small instances only."""
    import itertools
    n = N.shape[0]
    for r in range(1, n):
        for T in itertools.combinations(range(n), r):
            T = list(T); C = [j for j in range(n) if j not in T]
            eT = N[np.ix_(T, T)].sum() / 2; cut = N[np.ix_(T, C)].sum()
            s = W[T].sum()
            if cut == 0 or s <= eT + tol or s >= eT + cut - tol:
                return False
    return True


def win_totals(Wm):
    return Wm.sum(axis=1)


def fit(N, W, tol=1e-10, maxit=500, theta0=None, lam=0.0):
    """MLE of BT given schedule N and win totals W (sufficient statistic).
    Zermelo/MM warm start, then damped Newton. Returns theta (sum zero).
    Raises ValueError if not converged (check mle_exists_W first)."""
    n = N.shape[0]
    W = np.asarray(W, float)
    scale = max(1.0, float(N.sum()))
    if theta0 is None and lam > 0:
        th = np.zeros(n)
    elif theta0 is None:
        p = np.ones(n)
        for _ in range(50):                      # MM (Hunter 2004) on pi = exp(theta)
            den = (N / (p[:, None] + p[None, :])).sum(axis=1)
            p = np.maximum(W, 1e-300) / den
            p /= np.exp(np.log(p).mean())
        th = np.log(p); th -= th.mean()
    else:
        th = theta0 - theta0.mean()
    for _ in range(maxit):
        P = expit(th[:, None] - th[None, :])
        g = W - (N * P).sum(axis=1) - lam * th
        if np.max(np.abs(g)) < tol * scale:
            return th
        Wt = N * P * (1 - P)
        L = np.diag(Wt.sum(axis=1)) - Wt
        step = np.linalg.solve(L + (lam * np.eye(n) if lam > 0 else np.ones((n, n)) / n), g)
        step -= step.mean()
        t, f0 = 1.0, loglik(N, W, th, lam)
        while loglik(N, W, th + t * step, lam) < f0 - 1e-13 * scale and t > 1e-12:
            t /= 2
        th = th + t * step
        th -= th.mean()
        if np.max(np.abs(th)) > 80:
            raise ValueError("MLE diverges")
    raise ValueError("no convergence")


def loglik(N, W, th, lam=0.0):
    D = th[:, None] - th[None, :]
    # sum_i th_i W_i - sum_{i<j} N_ij log(e^th_i + e^th_j)
    lse = np.logaddexp(th[:, None], th[None, :])
    return float(th @ W - 0.5 * (N * lse).sum() - 0.5 * lam * th @ th)


def laplacian(N, th):
    P = expit(th[:, None] - th[None, :])
    Wt = N * P * (1 - P)
    return np.diag(Wt.sum(axis=1)) - Wt


def resist(L, lam=0.0):
    """effective resistances; with lam > 0 the grounded version (L + lam I)^{-1}."""
    Lp = np.linalg.inv(L + lam * np.eye(L.shape[0])) if lam > 0 else np.linalg.pinv(L)
    d = np.diag(Lp)
    return d[:, None] + d[None, :] - 2 * Lp, Lp


def topk(th, k):
    return set(np.argsort(-th)[:k].tolist())


def margin(th, S):
    S = list(S); T = [j for j in range(len(th)) if j not in S]
    return min(th[i] for i in S) - max(th[j] for j in T)


def ellipsoid_cert(th, L, S, r, eps=0.0):
    """Exact certificate over {theta: (theta-th)^T L (theta-th) <= r^2, sum 0} + l_inf ball eps on theta.
    Returns min over pairs of th_i - th_j - r sqrt(R_ij) - 2 eps."""
    R, _ = resist(L)
    S = list(S); T = [j for j in range(len(th)) if j not in S]
    return min(th[i] - th[j] - r * np.sqrt(R[i, j]) - 2 * eps for i in S for j in T)
