#!/usr/bin/env python3
"""The full 10-module battery (M1-M10). Resumable: skips any module whose out/<name>.json
exists. Run: python run_full.py   (long-running; safe to interrupt and re-run.)
"""
import subprocess, sys, json, time, os
import config

MODS = ["mod1_direction", "mod2_sentiment", "mod3_selfother", "mod4_causal", "mod5_convergence",
        "mod6_introspection", "mod7_persona", "mod8_developmental", "mod9_transfer", "mod10_robustness"]

res = {}
t0 = time.time()
for d in MODS:
    out = os.path.join(config.OUT, d + ".json")
    if os.path.exists(out):
        print("skip (done):", d); res[d] = ["DONE", 0]; continue
    print("\n" + "#" * 72 + f"\n# {d}\n" + "#" * 72)
    s = time.time()
    rc = subprocess.run([sys.executable, d + ".py"]).returncode
    res[d] = ["OK" if rc == 0 else "FAIL", round(time.time() - s)]

dig = {d: json.load(open(os.path.join(config.OUT, d + ".json")))
       for d in MODS if os.path.exists(os.path.join(config.OUT, d + ".json"))}
json.dump(dig, open(os.path.join(config.OUT, "FULL_DIGEST.json"), "w"), indent=2, default=float)

print("\n" + "=" * 72)
print(f"FULL BATTERY SUMMARY  (wall {round(time.time() - t0)}s)")
for d in MODS:
    print(f"  {res[d][0]:8} {res[d][1]:6}s  {d}")
print("digest -> out/FULL_DIGEST.json")
