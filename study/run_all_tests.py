#!/usr/bin/env python3
"""Run the whole test suite as isolated subprocesses (each frees the GPU fully),
print one PASS/FAIL summary, and save test_report.json. Run: python run_all_tests.py
"""
import subprocess, sys, json, time

TESTS = [
    "test_env",
    "test_load",
    "test_direction",
    "test_steering_signals",
    "test_predict",
    "test_persona",
    "test_developmental",
    "test_transfer",
    "test_seed_stability",
]

res = {}
t0 = time.time()
for t in TESTS:
    print("\n" + "#" * 78 + f"\n# {t}\n" + "#" * 78)
    s = time.time()
    rc = subprocess.run([sys.executable, "-m", f"tests.{t}"]).returncode
    res[t] = ["PASS" if rc == 0 else "FAIL", round(time.time() - s)]

print("\n" + "=" * 78)
print(f"SUMMARY  (wall {round(time.time() - t0)}s)")
for t in TESTS:
    st, dt = res[t]
    print(f"  {st}  {dt:5}s  {t}")
json.dump(res, open("test_report.json", "w"), indent=2)
allok = all(v[0] == "PASS" for v in res.values())
print("=" * 78)
print("ALL PASS -> cleared for the full GPU run (Phase 3)." if allok
      else "FAILURES above -> inspect before Phase 3.")
sys.exit(0 if allok else 1)
