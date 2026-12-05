"""BT-22: independent check of a certificate file. Uses ONLY rigorous.py (python-flint ball arithmetic) and the
data in the file: no optimiser, no numpy. The candidate centres and barriers in the file are untrusted.
Usage: verify_certificate.py CERT.json[.gz]  -> prints VERIFIED or NOT VERIFIED with the reason."""
import gzip, json, sys, time
import rigorous as rg
p = sys.argv[1]
c = json.load(gzip.open(p, "rt") if p.endswith(".gz") else open(p))
inst = rg.Inst(c["N"], c["Wm"], c["lam"], c["unit"])
t0 = time.process_time()
if c["method"] == "t4":
    ok, why = rg.verify_T4(inst, c["S"], c["m"], c["theta"], c["D"], c.get("mu"))
elif c["method"] == "t4_look1":
    ok, why = rg.verify_look1(inst, c["S"], c["m"], c["theta"], c["children"], c.get("mu"))
else:
    raise SystemExit("unknown method")
n_ch = len(c.get("children", {}))
print(json.dumps({"file": p, "method": c["method"], "m": c["m"], "S": [c["teams"][i] for i in c["S"]] if "teams" in c else c["S"],
                  "players": inst.n, "games": sum(map(sum, c["N"])) / 2, "branches_checked": n_ch,
                  "verdict": "VERIFIED" if ok else "NOT VERIFIED", "detail": str(why), "cpu_s": round(time.process_time() - t0, 2)}))
sys.exit(0 if ok else 1)
