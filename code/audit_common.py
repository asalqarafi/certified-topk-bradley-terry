"""Shared driver for BT-17/18/19: produce float certificates (cert3) for one instance, then re-check every
STABLE claim and every UNSTABLE witness with the independent rigorous verifier (rigorous.py).

Per instance and top-k set S, for budgets counted in steps of `unit`:
  T2b(all pairs C), T2b(edge C), T4 (Kleene barrier), T4+R (first-step branching), and for ridge also
  T4 with the explicit supersolution 2 m unit / lam iterated downward (BT-18).
  Attack: greedy exact refits (upper bound with explicit witness).
Outputs float claims, rigorous verdicts, CPU seconds.
"""
import time
import numpy as np
from bt import fit, laplacian, mle_exists, margin
import cert3
import rigorous as rg


def t2b_float(N, Wm, S, th0, lam, unit, edges_only, mmax=60):
    n = N.shape[0]; B = laplacian(N, th0) + lam * np.eye(n)
    Bp = np.linalg.inv(B) if lam > 0 else np.linalg.pinv(B); d = np.diag(Bp); RB = d[:, None] + d[None, :] - 2 * Bp
    C = np.sqrt(max(RB[a, b] for a in range(n) for b in range(n) if (N[a, b] > 0 or not edges_only) and a != b))
    fl = sorted((unit * np.sqrt(RB[a, b]) for a in range(n) for b in range(n)
                 for _ in range(int(round(Wm[a, b] / unit)))), reverse=True)
    T = [j for j in range(n) if j not in S]; best = 0
    for m in range(1, mmax + 1):
        A = sum(fl[:m])
        if C * A >= 1: break
        F = -np.log(1 - C * A) / C
        if all(th0[i] - th0[j] > np.sqrt(RB[i, j]) * F for i in S for j in T): best = m
        else: break
    return best


def greedy_attack(N, Wm, S, lam, unit, mmax):
    """greedy exact attack: at each step apply the single step that minimises the refitted margin."""
    Wc = Wm.copy(); n = N.shape[0]
    for m in range(1, mmax + 1):
        best = None
        for a in range(n):
            for b in range(n):
                if Wc[a, b] < unit - 1e-12:
                    continue
                W2 = Wc.copy(); W2[a, b] -= unit; W2[b, a] += unit
                if lam == 0 and not mle_exists(W2):
                    continue
                mg = margin(fit(N, W2.sum(1), lam=lam), S)
                if best is None or mg < best[0]:
                    best = (mg, a, b)
        if best is None:
            return None, None, None
        mg, a, b = best
        Wc[a, b] -= unit; Wc[b, a] += unit
        if mg <= 1e-9:
            return m, Wc, float(mg)
    return None, None, None


def audit(N, Wm, S, lam, unit, mmax=40, do_down=True, do_attack=True, do_look=True):
    N = np.asarray(N, float); Wm = np.asarray(Wm, float); S = sorted(int(i) for i in S)
    inst = rg.Inst(N.tolist(), Wm.tolist(), lam, unit)
    rec = {"lam": lam, "unit": unit, "n": int(N.shape[0]), "games": float(N.sum() / 2), "S": S}
    th = cert3.fit_center(N, Wm, lam)
    mu = cert3.mu_hint(N, th) if lam == 0 else None
    cen = rg.center(inst, th.tolist(), mu)
    rec["center_ok"] = cen[0] is not None
    rec["center_delta"] = float(cen[1].mid()) if cen[0] is not None else str(cen[1])
    rec["margin_float"] = float(margin(th, S))
    # --- T2b ---
    for name, eo in (("t2b_all", False), ("t2b_edges", True)):
        t0 = time.process_time(); m = t2b_float(N, Wm, S, th, lam, unit, eo, mmax); t1 = time.process_time()
        v = rg.verify_T2b(inst, S, m, th.tolist(), eo, mu, cen=cen) if m >= 1 else (True, "m=0")
        rec[name] = {"m": m, "cpu": t1 - t0, "rig": bool(v[0]), "why": str(v[1]), "cpu_rig": time.process_time() - t1}
    # --- T4 root (Kleene) ---
    t0 = time.process_time()
    m, pay = cert3.max_certified(lambda mm: cert3.certify_T4(N, Wm, S, mm, lam, unit, "up"), mmax)
    t1 = time.process_time()
    if m >= 1:
        v = rg.verify_T4(inst, S, m, th.tolist(), pay[2].tolist(), mu, cen=cen)
    else:
        v = (True, "m=0")
    rec["t4"] = {"m": m, "cpu": t1 - t0, "rig": bool(v[0]), "why": str(v[1]), "cpu_rig": time.process_time() - t1,
                 "iters": pay[3]["iters"] if pay else None}
    D_up = pay[2] if pay else None
    # --- BT-18: downward from 2 m unit / lam ---
    if lam > 0 and do_down:
        t0 = time.process_time()
        md, payd = cert3.max_certified(lambda mm: cert3.certify_T4(N, Wm, S, mm, lam, unit, "down"), mmax)
        t1 = time.process_time()
        r = {"m": md, "cpu": t1 - t0}
        if md >= 1:
            v = rg.verify_T4(inst, S, md, th.tolist(), payd[2].tolist(), None, cen=cen)
            r.update({"rig": bool(v[0]), "why": str(v[1]), "iters": payd[3]["iters"],
                      "start": 2 * md * unit / lam, "hist_max": payd[3]["hist_max"][:6] + payd[3]["hist_max"][-1:]})
            # rigorous check of the explicit supersolution itself at budget md (Corollary of T4c)
            E = inst.E
            Dbar = [2.0 * md * unit / lam] * len(E)
            okbar, _ = rg.check_barrier(inst, cen[0], cen[1], Dbar, md)
            r["explicit_supersolution_rig"] = bool(okbar)
            # least fixed point (Kleene) vs downward limit at the same budget
            okm, thm, Dm_, _ = cert3.certify_T4(N, Wm, S, md, lam, unit, "up")
            if Dm_ is not None:
                r["max_rel_diff_down_vs_up"] = float(np.max(np.abs(payd[2] - Dm_) / np.maximum(Dm_, 1e-300)))
        rec["t4_down"] = r
    # --- T4 + R (depth-1 branching) ---
    if do_look:
        t0 = time.process_time()
        ml, payl = cert3.max_certified(lambda mm: cert3.certify_look1(N, Wm, S, mm, lam, unit), mmax)
        t1 = time.process_time()
        if ml >= 1:
            v = rg.verify_look1(inst, S, ml, th.tolist(), payl[2], mu)
        else:
            v = (True, "m=0")
        rec["t4_look1"] = {"m": ml, "cpu": t1 - t0, "rig": bool(v[0]), "why": str(v[1]), "cpu_rig": time.process_time() - t1}
    # --- attack ---
    if do_attack:
        t0 = time.process_time()
        ma, Wc, mg = greedy_attack(N, Wm, S, lam, unit, mmax)
        t1 = time.process_time()
        a = {"m": ma, "cpu": t1 - t0, "float_margin": mg}
        if ma is not None:
            inst2 = rg.Inst(N.tolist(), Wc.tolist(), lam, unit)
            th2 = cert3.fit_center(N, Wc, lam)
            v = rg.verify_gap(inst2, S, th2.tolist(), cert3.mu_hint(N, th2) if lam == 0 else None, -1)
            a["rig"] = bool(v[0]); a["why"] = str(v[1])
            a["witness_steps"] = [[int(x), int(y), float((Wm[x, y] - Wc[x, y]) / unit)]
                                  for x in range(N.shape[0]) for y in range(N.shape[0]) if Wm[x, y] - Wc[x, y] > 1e-12]
        rec["attack"] = a
    return rec
