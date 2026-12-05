"""Independent check of every computable claim printed in the manuscript (P121).
Exact arithmetic (Fractions, integers) wherever the claim is exact; mpmath at 60 digits for logarithms;
stored result files for computer-certified counts. Also checks figures, references and included files.
Prints one line per check and ALL OK at the end (exit code 1 otherwise)."""
import hashlib
import csv, glob, gzip, itertools, json, os, re, statistics, sys
from fractions import Fraction as Fr
import mpmath as mp

mp.mp.dps = 60
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAN = os.path.join(ROOT, "manuscript"); RES = os.path.join(ROOT, "results")
ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'OK' if ok else 'FAIL'}] {name} {extra}")


tex = {os.path.basename(p): open(p).read() for p in glob.glob(os.path.join(MAN, "sections", "*.tex"))}
main = open(os.path.join(MAN, "main.tex")).read()
order = re.findall(r"\\input\{sections/(\w+)\}", main)
full = main
for name in order:
    full = full.replace("\\input{sections/%s}" % name, tex[name + ".tex"])
flat = " ".join(full.split())

# ---------------- Example 1 (one Flip defeats the first-order test), exact -----------------
lg = lambda p: mp.log(p / (1 - p))
gap = lg(mp.mpf(2) / 10) - lg(mp.mpf(10) / 90)
fo_worst = 1 / (10 * Fr(2, 10) * Fr(8, 10)); fo_other = 1 / (90 * Fr(1, 9) * Fr(8, 9))
after = lg(mp.mpf(1) / 10) - lg(mp.mpf(1) / 9)
report("Ex.1 gap = log 2", abs(gap - mp.log(2)) < mp.mpf(10) ** -50)
report("Ex.1 first-order damages 5/8 and 9/80", fo_worst == Fr(5, 8) and fo_other == Fr(9, 80))
report("Ex.1 first-order margin log2 - 5/8 = 0.068 > 0", mp.log(2) - mp.mpf(5) / 8 > 0 and
       mp.nstr(mp.log(2) - mp.mpf(5) / 8, 2) == "0.068")
report("Ex.1 refit after Flip = log(8/9) = -0.118 < 0", abs(after - mp.log(mp.mpf(8) / 9)) < mp.mpf(10) ** -50 and
       mp.nstr(after, 3) == "-0.118")
report("Ex.1 numbers printed", all(s in flat for s in ("0.625", "0.1125", "\\log(8/9)", "0.068")))
e23 = json.load(open(os.path.join(RES, "exp23_out.json")))
report("Ex.1 rigorous checks stored (exp23)", e23["original_topk_certified"][0] and e23["flipped_gap_certainly_negative"][0])

# ---------------- Premier League 2023-24: totals, balance, exact radii (Corollary 1) --------
rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "E0_2324.csv"))))
teams = sorted({r["HomeTeam"] for r in rows}); ix = {t: i for i, t in enumerate(teams)}; n = len(teams)
Nm = [[0] * n for _ in range(n)]; w = [[Fr(0)] * n for _ in range(n)]
for r in rows:
    h, a = ix[r["HomeTeam"]], ix[r["AwayTeam"]]; Nm[h][a] += 1; Nm[a][h] += 1
    s = {"H": Fr(1), "D": Fr(1, 2), "A": Fr(0)}[r["FTR"]]
    w[h][a] += s; w[a][h] += 1 - s
report("EPL: 380 matches, double round robin (N_ij = 2)", len(rows) == 380 and
       all(Nm[i][j] == 2 for i in range(n) for j in range(n) if i != j))
W = [sum(w[i]) for i in range(n)]
order_t = sorted(range(n), key=lambda i: -W[i]); hp = [int(2 * W[i]) for i in order_t]
report("EPL: half-point totals 63, 61, 58, 48, 46 ... 13", hp[:5] == [63, 61, 58, 48, 46] and hp[-1] == 13 and hp[16:18] == [27, 20])


def A(i, j, m):            # m largest reductions of W_i - W_j, half-point steps (u = 1/2), capacities 2 w
    vals = []
    for z in range(n):
        if z == i: continue
        if z == j: vals += [Fr(1)] * int(2 * w[i][j])
        else: vals += [Fr(1, 2)] * int(2 * w[i][z])
    for z in range(n):
        if z not in (i, j): vals += [Fr(1, 2)] * int(2 * w[z][j])
    vals.sort(reverse=True)
    return sum(vals[:m])


def radii(k):
    S, T = order_t[:k], order_t[k:]
    le = min(next(m for m in range(0, 400) if A(i, j, m) >= W[i] - W[j]) for i in S for j in T)
    lt = min(next(m for m in range(0, 400) if A(i, j, m) > W[i] - W[j]) for i in S for j in T)
    return le, lt
rr = {k: radii(k) for k in (1, 4, 17)}
report("EPL exact radii (1,2), (1,2), (5,6)", rr == {1: (1, 2), 4: (1, 2), 17: (5, 6)}, str(rr))
# kappa_exist for half-point steps = minimum directed cut of the half-point win graph (Proposition 2), by max-flow
cap = [[int(2 * w[i][j]) for j in range(n)] for i in range(n)]


def maxflow(s0, t0):
    R_ = [row[:] for row in cap]; flow = 0
    while True:
        par = [-1] * n; par[s0] = s0; q = [s0]
        for x in q:
            for y in range(n):
                if par[y] < 0 and R_[x][y] > 0: par[y] = x; q.append(y)
        if par[t0] < 0: return flow
        path = []; y = t0
        while y != s0: path.append((par[y], y)); y = par[y]
        f = min(R_[a][b] for a, b in path)
        for a, b in path: R_[a][b] -= f; R_[b][a] += f
        flow += f
best = min(min(maxflow(0, t), maxflow(t, 0)) for t in range(1, n))
e3 = json.load(open(os.path.join(RES, "app03v2_out.json")))
report("EPL kappa_exist = 13 half points (max-flow min dicut; equals stored value)", best == 13 and e3["kappa_exist_halfpoints"] == 13, f"min dicut {best}")
ke = best
report("EPL: kappa_exist > 6 so every perturbation in the radii has an MLE", ke > 6)
e20 = json.load(open(os.path.join(RES, "exp20_out.json")))
cert = {(c["lam"], c["k"]): tuple((c[k]["m"], c[k]["rig"]) for k in ("t2b_edges", "t4", "t4_look1")) for c in e20["certificates"]}
report("EPL full-season certificates k=17: 2, 2, 3 (verified)", all(cert[(l, 17)] == ((2, True), (2, True), (3, True)) for l in (0.0, 0.5)))

# ---------------- Gadget of Theorem 7 on C6, exact enumeration ------------------------------
v = 6; E = [tuple(sorted((i, (i + 1) % v))) for i in range(v)]; d = 2 * v + 3; N_ = 1 + v + d
X = 0; P = list(range(1, v + 1)); Z = list(range(v + 1, N_))
base = set()
for z in Z: base.add((X, z))
for p in P: base.add((p, X))
for a in range(d):
    for s_ in range(1, (d - 1) // 2 + 1): base.add((Z[a], Z[(a + s_) % d]))
for u in range(v):
    for u2 in range(u + 1, v):
        if (u, u2) not in E: base.add((P[u], P[u2]))
deg = [sum(1 for e in E if u in e) for u in range(v)]
for u in range(v):
    f = 1 + sum(1 for u2 in range(v) if (P[u], P[u2]) in base); r_ = d - deg[u] - f
    assert 0 < r_ < d
    for i_, z in enumerate(Z): base.add((P[u], z) if i_ < r_ else (z, P[u]))


def strongly_connected(arcs, nn):
    adj = [[] for _ in range(nn)]; radj = [[] for _ in range(nn)]
    for a, b in arcs: adj[a].append(b); radj[b].append(a)
    def reach(g):
        seen = {0}; st = [0]
        while st:
            x = st.pop()
            for y in g[x]:
                if y not in seen: seen.add(y); st.append(y)
        return len(seen) == nn
    return reach(adj) and reach(radj)
counts = []
for o in itertools.product([0, 1], repeat=v):
    arcs = set(base) | {(P[a], P[b]) if s_ else (P[b], P[a]) for (a, b), s_ in zip(E, o)}
    Wt = [0] * N_
    for a, b in arcs: Wt[a] += 1
    assert all(((a, b) in arcs) != ((b, a) in arcs) for a in range(N_) for b in range(a + 1, N_))
    assert strongly_connected(arcs, N_) and max(Wt[z] for z in Z) < Wt[X]
    counts.append(sum(1 for z in range(N_) if z != X and Wt[z] >= Wt[X]))
report("Gadget C6: 64 completions, round robin, MLE exists in all, max = alpha = 3", len(counts) == 64 and max(counts) == 3)

# ---------------- Stored computer-certified counts (Tables 1-3) ----------------------------
sm = json.load(open(os.path.join(RES, "summary_bt17_20.json")))
b = sm["bt14_replay"]
t1 = {"0.0": [(7, 60, 3), (10, 65, 8), (24, 71, 14)], "0.5": [(17, 52, 2), (33, 60, 10), (50, 82, 32)]}
okt = sm["bt14_replay"]["mismatch_vs_exp15v2"] == 0
for lam, rows_ in t1.items():
    for k, (c_, dd, nt) in zip(("t2b_edges", "t4", "t4_look1"), rows_):
        x = b[lam][k]; okt &= (x["claims"], x["rig_verified"], x["decided"], x["decided_nontrivial"]) == (c_, c_, dd, nt)
    okt &= b[lam]["witness_verified"] == 100
okt &= b["0.0"]["nontrivial"] == 43 and b["0.5"]["nontrivial"] == 50
okt &= (b["0.0"]["look_gt_t4"], b["0.0"]["look_gt_t4_and_decided"], b["0.5"]["look_gt_t4"], b["0.5"]["look_gt_t4_and_decided"]) == (15, 6, 31, 22)
okt &= max(b["0.0"]["center_delta_max"], b["0.5"]["center_delta_max"]) <= 6.4e-11
report("Table 1 and text: random benchmark counts", okt)
okt &= True
for row in ("& 7 & 60 (3) & 17 & 52 (2)", "& 10 & 65 (8) & 33 & 60 (10)", "& 24 & 71 (14) & 50 & 82 (32)"):
    okt &= row in flat
report("Table 1 rows printed", okt)
b18 = sm["bt18"]
report("BT-18: supersolution 100/100, <=77 iterations, same m in 98, limits 7.92/7.83",
       (b18["explicit_supersolution_verified"], b18["down_iters_max"], b18["down_m_eq_up_m"]) == (100, 77, 98) and
       sorted(map(tuple, b18["down_lt_up"])) == [(31, 10, 1, 2), (33, 17, 1, 2)])
irr = sm["irregular_scale"]
t2 = {"n8_lam0.0": (65, 22, 5, 94, 37, 20, 108, 42, 25, 214), "n8_lam0.5": (70, 22, 5, 97, 38, 21, 114, 44, 27, 214),
      "n12_lam0.0": (96, 16, 3, 130, 28, 15, 150, 39, 26, 293), "n12_lam0.5": (98, 18, 5, 139, 34, 21, 154, 43, 30, 294)}
okt = True
for key, t in t2.items():
    x = irr[key]; got = []
    for k in ("t2b_edges", "t4", "t4_look1"):
        got += [x[k]["sum_certified"], x[k]["decided"], x[k]["decided_nontrivial"]]
        okt &= x[k]["claims"] == x[k]["rig_verified"]
    okt &= tuple(got + [x["sum_attack"]]) == t and x["witness_verified"] == 60
    row = "& %d (%d/%d) & %d (%d/%d) & %d (%d/%d) & %d" % t
    okt &= row in flat
okt &= irr["n8_lam0.5"]["t2b_edges"]["decided"] + irr["n12_lam0.5"]["t2b_edges"]["decided"] == 40
okt &= irr["n8_lam0.5"]["t4"]["decided"] + irr["n12_lam0.5"]["t4"]["decided"] == 72
okt &= irr["n8_lam0.5"]["t4_look1"]["decided"] + irr["n12_lam0.5"]["t4_look1"]["decided"] == 87
okt &= (irr["n8_lam0.0"]["nontrivial"], irr["n12_lam0.0"]["nontrivial"]) == (43, 47)
report("Table 2 and 40/72/87 of 120", okt)
R19 = [json.loads(l) for f in glob.glob(os.path.join(RES, "exp19", "*.jsonl")) for l in open(f)]
R18 = [json.loads(l) for f in glob.glob(os.path.join(RES, "exp18", "*.jsonl")) for l in open(f)]
med = lambda xs: statistics.median(xs)
c12 = {lam: [r for r in R19 if r["n"] == 12 and r["lam"] == lam] for lam in (0.0, 0.5)}
gm = {nn: med([r["games"] for r in R19 if r["n"] == nn]) for nn in (8, 12)}
vals = {lam: (round(med([r["t2b_edges"]["cpu"] for r in c]) * 1e3, 1), round(med([r["t4"]["cpu"] for r in c]) * 1e3, 1),
              round(med([r["t4_look1"]["cpu"] for r in c]), 2),
              round(med([sum(r[k]["cpu_rig"] for k in ("t2b_all", "t2b_edges", "t4", "t4_look1")) for r in c]), 1)) for lam, c in c12.items()}
report("CPU medians n=12 (1.2/1.0 ms, 15.5/14.0 ms, 0.58/0.50 s, 1.6/1.4 s) and games 392/866",
       vals == {0.0: (1.2, 15.5, 0.58, 1.6), 0.5: (1.0, 14.0, 0.5, 1.4)} and gm == {8: 392, 12: 866}, str(vals))
maxatt = max(r["attack"]["m"] or 0 for r in R19)
lo = min(mp.log10(r["center_delta"]) for r in R18 + R19); hi = max(mp.log10(r["center_delta"]) for r in R18 + R19)
n220 = sum(1 for r in R18 + R19 if r["t4"]["m"] >= 1 and r["t4"]["rig"])
report("440 instances, all centres enclosed, radii 10^-15.2..10^-9.4, 220 verified T4 claims, max witness 36",
       len(R18 + R19) == 440 and all(r["center_ok"] for r in R18 + R19) and mp.nstr(lo, 3) == "-15.2" and
       mp.nstr(hi, 2) == "-9.4" and n220 == 220 and maxatt == 36)
sp = sm["sports"]["summary"]
okt = True
for key, t in (("mlb", (24, 22, 6, 22, 6, 23, 7, 8)), ("epl", (16, 9, 2, 10, 3, 14, 7, 9))):
    x = sp[key]
    got = (x["witness_verified"], x["t2b_edges"]["decided"], x["t2b_edges"]["decided_nontrivial"], x["t4"]["decided"],
           x["t4"]["decided_nontrivial"], x["t4_look1"]["decided"], x["t4_look1"]["decided_nontrivial"], x["nontrivial"])
    okt &= got == t
    okt &= ("& %d & %d (%d) & %d (%d) & %d (%d)" % t[:7]) in flat
okt &= sp["epl"]["witness_unverified"] == 2
rows_sp = sm["sports"]["rows"]
claims = sum(1 for r in rows_sp for k in ("t2b_all", "t2b_edges", "t4", "t4_look1") if r[k] >= 1)
okt &= all(r[k + "_rig"] for r in rows_sp for k in ("t2b_all", "t2b_edges", "t4", "t4_look1"))
nt17 = sum(1 for r in rows_sp if r["attack"] and r["attack"] > 1 and r["attack_rig"])
okt &= nt17 == 17 and len(rows_sp) == 42
report("Table 3, 42 configurations, 17 nontrivial in Figure 11, all sports claims verified", okt, f"claims {claims}")
mlb = [r for r in rows_sp if (r["dataset"], r["G"], r["lam"], r["k"]) == ("mlb", 810, 0.5, 1)][0]
report("MLB 810 ridge k=1: T4 1, T4+R 2, verified attack 3", (mlb["t4"], mlb["t4_look1"], mlb["attack"], mlb["attack_rig"]) == (1, 2, 3, True))
c = json.load(gzip.open(os.path.join(RES, "bt22", "cert_mlb810_ridge_k1_m2.json.gz"), "rt"))
NN = c["N"]; ne = sum(1 for a in range(30) for b2 in range(a + 1, 30) if NN[a][b2] > 0)
logv = json.loads(open(os.path.join(RES, "bt22", "bt22.log")).read().splitlines()[-1])
report("BT-22 certificate: 30 clubs, 810 games, 220 edges, 388 branches, VERIFIED, 118 s",
       len(NN) == 30 and sum(map(sum, NN)) == 1620 and ne == 220 and len(c["children"]) == 388 and
       logv["verdict"] == "VERIFIED" and logv["branches_checked"] == 388 and round(logv["cpu_s"]) == 118 and c["teams"][c["S"][0]] == "TBA")
e13 = json.load(open(os.path.join(RES, "exp_small_radii_out_61.json")))
report("63 small instances: dicut = enumeration 63/63, rank<exist 18, rank>=exist 45",
       (e13["summary"]["exist_enum_eq_dicut_when_reached"], e13["summary"]["rank_lt_exist"], e13["summary"]["rank_ge_exist"]) == (63, 18, 45))

# ---------------- Manuscript structure ------------------------------------------------------
abs_ = re.search(r"\\abstract\{(.*?)\}\n\\keyword", main, re.S).group(1)
kw = re.search(r"\\keyword\{(.*?)\}", main).group(1).split(";")
report("abstract <= 200 words, no citations; 3-10 keywords; MSC present", len(abs_.split()) <= 200 and "\\cite" not in abs_ and
       3 <= len(kw) <= 10 and "\\MSC{" in main, f"{len(abs_.split())} words, {len(kw)} keywords")
labels = re.findall(r"\\label\{(fig:[\w-]+)\}", full)
okf = len(labels) >= 8 and len(set(labels)) == len(labels)
for lab in labels:
    pos_fig = full.rfind("\\begin{figure}", 0, full.index("\\label{%s}" % lab))
    first_ref = full.find("Figure~\\ref{%s}" % lab)
    okf &= 0 <= first_ref < pos_fig
    if not (0 <= first_ref < pos_fig): print("   figure not cited before it appears:", lab)
report(f"{len(labels)} figures, each cited with Figure~\\ref before it appears", okf)
inc = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", full)
oki = all(os.path.exists(os.path.join(MAN, p)) and os.path.exists(os.path.join(MAN, p[:-4] + ".png")) for p in inc)
scripts = {os.path.basename(p)[:-3] for p in glob.glob(os.path.join(HERE, "figures", "fig_*.py"))}
oki &= all(os.path.basename(p)[:-4] in scripts for p in inc) and os.path.exists(os.path.join(HERE, "figures", "make_figures.sh"))
inputs = re.findall(r"\\input\{([^}]+)\}", main)
oki &= all(os.path.exists(os.path.join(MAN, p + ".tex")) for p in inputs)
report("every included figure (PDF+PNG), script and section file exists", oki, f"{len(inc)} figures, {len(inputs)} inputs")
caps = re.findall(r"\\caption\{(.*?)\\label\{fig:", full, re.S)
report("every figure caption states its evidence level", all(re.search(r"proved|certified|numerical|method, no data|exact", c_) for c_ in caps))
bib = open(os.path.join(MAN, "references.bib")).read()
keys = set(re.findall(r"@\w+\{([^,]+),", bib)); cites = set(k.strip() for c_ in re.findall(r"\\cite\{([^}]+)\}", full) for k in c_.split(","))
entries = re.findall(r"@\w+\{[^@]+", bib)
report("all citations defined; every bib entry has a DOI or arXiv id", cites <= keys and all(("doi=" in e) or ("eprint=" in e) for e in entries),
       f"{len(cites)} cited / {len(keys)} entries")
refs = re.findall(r"\\ref\{([^}]+)\}", full); labs_all = set(re.findall(r"\\label\{([^}]+)\}", full))
report("all \\ref targets exist", set(refs) <= labs_all, str(set(refs) - labs_all))
low = full.lower()
_H = {'03ecab669ba200ba', '24d7f03d8dc3c366', '7c82602500857aa6', '837dbfe793d67b89', 'a89604ce57440711', 'b81e03f3620d3b43', 'df23d9884b100c8a'}  # sha256 prefixes of internal forbidden terms
bad = sorted({w for w in re.findall(r"[a-z0-9]+", low) if hashlib.sha256(w.encode()).hexdigest()[:16] in _H})
names13 = [p for p in glob.glob(os.path.join(ROOT, "**", "*13*"), recursive=True) if "/.git/" not in p and True]
report("no forbidden terms in manuscript", not bad, str(bad))
report("no file or directory name contains 13", not names13, str(names13))
report("Retrosheet notice and football-data source in data statement",
       "obtained free of charge from and is copyrighted by Retrosheet" in main and "football-data.co.uk" in main)
report("GenAI declaration names Claude and ChatGPT", "Claude (Anthropic)" in main and "ChatGPT (OpenAI)" in main)
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
