"""BT-22: write a self-contained certificate file for one audit claim (producer side, floating point).
Usage: make_certificate.py DATASET G LAM K METHOD M OUT.json[.gz]
  DATASET in {mlb, epl} as in app04_bt19.py; METHOD in {t4, t4_look1}."""
import gzip, json, sys
import numpy as np
sys.argv, args = sys.argv[:1], sys.argv[1:]
ds, G, LAM, K, METHOD, M, OUT = args[0], int(args[1]), float(args[2]), int(args[3]), args[4], int(args[5]), args[6]
import csv
from bt import fit, topk
import cert3
if ds == "mlb":
    rows = list(csv.reader(open("data/mlb_gl2023.txt"))); rows.sort(key=lambda r: (r[0], int(r[1])))
    teams = sorted(set(r[3] for r in rows) | set(r[6] for r in rows)); idx = {t: i for i, t in enumerate(teams)}
    n = len(teams); N = np.zeros((n, n)); Wm = np.zeros((n, n)); unit = 1.0
    for r in rows[:G]:
        v, h = idx[r[3]], idx[r[6]]; N[v, h] += 1; N[h, v] += 1
        if int(r[9]) > int(r[10]): Wm[v, h] += 1
        else: Wm[h, v] += 1
else:
    raise SystemExit("only mlb implemented for the certificate package")
th = fit(N, Wm.sum(1), lam=LAM, tol=1e-13); S = sorted(topk(th, K))
cert = {"dataset": ds, "G": G, "teams": teams, "lam": LAM, "unit": unit, "S": S, "m": M, "method": METHOD,
        "N": N.tolist(), "Wm": Wm.tolist()}
if METHOD == "t4":
    ok, th0, D, info = cert3.certify_T4(N, Wm, set(S), M, LAM, unit, "up"); assert ok
    cert.update({"theta": th0.tolist(), "D": D.tolist(), "mu": cert3.mu_hint(N, th0) if LAM == 0 else None})
else:
    ok, th0, ch = cert3.certify_look1(N, Wm, set(S), M, LAM, unit); assert ok
    cert.update({"theta": th0.tolist(), "children": ch, "mu": cert3.mu_hint(N, th0) if LAM == 0 else None})
op = gzip.open if OUT.endswith(".gz") else open
with op(OUT, "wt") as f:
    json.dump(cert, f)
print("wrote", OUT, "children" if METHOD != "t4" else "", len(cert.get("children", {})))
