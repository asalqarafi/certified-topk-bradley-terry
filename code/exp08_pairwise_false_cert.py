"""exp08 (C1): frequency of FALSE top-k certificates (certified set != true top-k) under BT round robin.
Rules (Wald, Fisher information at the MLE, level alpha = 0.05):
  pairwise-unadjusted: all k(n-k) gaps > z_{1-a/2} sqrt(R_ij)
  bonferroni:          all gaps > z_{1-a/(2k(n-k))} sqrt(R_ij)
  ellipsoid:           all gaps > sqrt(chi2_{n-1,1-a}) sqrt(R_ij)
S = top-k of the MLE. A false certificate = rule certifies and S != true top-k.
Usage: SEED NREP n k M spacing
"""
import json, sys
import numpy as np
from scipy.stats import chi2, norm
from scipy.special import expit
from bt import fit, laplacian, resist, topk, mle_exists

seed, nrep, n, k, M = map(int, sys.argv[1:6]); spacing = float(sys.argv[6])
rng = np.random.default_rng(seed)
theta = spacing * np.arange(n)[::-1].astype(float); theta -= theta.mean()
true_S = set(range(k))
a = 0.05
crit = {"pairwise": norm.ppf(1 - a / 2), "bonferroni": norm.ppf(1 - a / (2 * k * (n - k))),
        "ellipsoid": np.sqrt(chi2.ppf(1 - a, n - 1))}
N = M * (np.ones((n, n)) - np.eye(n))
cnt = {r: {"certified": 0, "false": 0} for r in crit}; used = 0
for _ in range(nrep):
    Wm = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            w = rng.binomial(M, expit(theta[i] - theta[j])); Wm[i, j], Wm[j, i] = w, M - w
    if not mle_exists(Wm):
        continue
    used += 1
    th = fit(N, Wm.sum(1)); S = topk(th, k); R, _ = resist(laplacian(N, th))
    T = [j for j in range(n) if j not in S]
    for r, c in crit.items():
        if all(th[i] - th[j] > c * np.sqrt(R[i, j]) for i in S for j in T):
            cnt[r]["certified"] += 1
            cnt[r]["false"] += int(S != true_S)
out = {"n": n, "k": k, "M": M, "spacing": spacing, "reps_used": used, "crit": crit,
       "rates": {r: {"certify": v["certified"] / used, "false_cert": v["false"] / used} for r, v in cnt.items()}}
print(json.dumps(out))
json.dump(out, open(f"exp08_out_{n}_{k}_{M}_{spacing}.json", "w"))
