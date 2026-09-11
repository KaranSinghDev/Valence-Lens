#!/usr/bin/env python3
"""Phase 3: run the DO-set experiments sequentially (resumable: skips any whose
out/<name>.json already exists), then build out/DIGEST.json. Run: python run_all.py
"""
import subprocess, sys, json, time, os
import config

EXPS = [
    "exp_specificity",
    "exp_causal",
    "exp_convergence",
    "exp_confounds",
    "exp_persona",
    "exp_developmental",
    "exp_transfer",
]

res = {}
t0 = time.time()
for e in EXPS:
    out = os.path.join(config.OUT, e + ".json")
    if os.path.exists(out):
        print("skip (done):", e)
        res[e] = ["DONE(cached)", 0]
        continue
    print("\n" + "#" * 72 + f"\n# {e}\n" + "#" * 72)
    s = time.time()
    rc = subprocess.run([sys.executable, e + ".py"]).returncode
    res[e] = ["OK" if rc == 0 else "FAIL", round(time.time() - s)]

digest = {}
for e in EXPS:
    p = os.path.join(config.OUT, e + ".json")
    if os.path.exists(p):
        digest[e] = json.load(open(p))
json.dump(digest, open(os.path.join(config.OUT, "DIGEST.json"), "w"), indent=2, default=float)

print("\n" + "=" * 72)
print(f"PHASE-3 SUMMARY  (wall {round(time.time() - t0)}s)")
for e in EXPS:
    print(f"  {res[e][0]:12} {res[e][1]:5}s  {e}")
print("digest -> out/DIGEST.json")
allok = all(v[0] in ("OK", "DONE(cached)") for v in res.values())
sys.exit(0 if allok else 1)
