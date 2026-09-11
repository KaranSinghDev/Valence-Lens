#!/usr/bin/env python3
# Master Phase-3 runner: executes every step in order, resumable (skips a step whose output
# sentinel exists), isolates failures per-step, and writes out/PHASE3_DIGEST.json.
# Order: 00 audit -> 01 dump acts (GPU) -> 02 pre-registration -> 03 confirmatory (CPU) ->
#        04 asymmetry (GPU) -> 05 lock deliverable -> 06 breadth (optional, RUN_BREADTH=1).
# Usage:  python run_phase3.py            (core steps)
#         RUN_BREADTH=1 python run_phase3.py   (also the optional cross-family breadth)
import os, sys, json, time, subprocess
import config

OUT = config.OUT

# (script, sentinel-that-means-done or None to always run, always_rerun)
STEPS = [
    ("p3_00_audit.py",     "p3_00_audit.json",    False),
    ("p3_01_dump_acts.py", "acts_qwen7b_inst.pkl", False),
    ("p3_02_prereg.py",    "p3_02_prereg.json",   False),
    ("p3_03_confirm.py",   "p3_03_confirm.json",  False),
    ("p3_04_asymmetry.py", "p3_04_asymmetry.json", False),
    ("p3_07_behavior.py",  "p3_07_behavior.json",  False),
    ("p3_08_triangulate.py", "p3_08_triangulate.json", False),
    ("p3_05_lock.py",      "p3_final.json",       True),   # cheap; always refresh
    ("p3_06_breadth.py",   "p3_06_breadth.json",  False),  # self-skips unless RUN_BREADTH=1
]


def done(sentinel):
    return sentinel and os.path.exists(os.path.join(OUT, sentinel))


def main():
    t0 = time.time()
    res = {}
    for script, sentinel, always in STEPS:
        if done(sentinel) and not always:
            print(f"\n### skip (done): {script}  [{sentinel}]")
            res[script] = ["DONE", 0]; continue
        print("\n" + "#" * 72 + f"\n# {script}\n" + "#" * 72)
        s = time.time()
        rc = subprocess.run([sys.executable, script]).returncode
        res[script] = ["OK" if rc == 0 else "FAIL", round(time.time() - s)]
        if rc != 0:
            print(f"!! {script} exited {rc} (continuing; later steps may skip if they depend on it)")

    digest = {}
    for f in ["p3_00_audit", "p3_02_prereg", "p3_03_confirm", "p3_04_asymmetry",
              "p3_07_behavior", "p3_08_triangulate", "p3_final", "p3_06_breadth"]:
        p = os.path.join(OUT, f + ".json")
        if os.path.exists(p):
            try:
                digest[f] = json.load(open(p))
            except Exception as e:
                digest[f] = {"_error": str(e)}
    json.dump(digest, open(os.path.join(OUT, "PHASE3_DIGEST.json"), "w"), indent=2, default=float)

    print("\n" + "=" * 72 + f"\nPHASE-3 SUMMARY  (wall {round(time.time() - t0)}s)\n" + "=" * 72)
    for script, _, _ in STEPS:
        st, dt = res.get(script, ["-", 0])
        print(f"  {st:5} {dt:6}s  {script}")
    print("digest -> out/PHASE3_DIGEST.json")
    if "p3_final" in digest:
        f = digest["p3_final"]
        print("\nDELIVERABLE:", f.get("asymmetry_one_line", ""))


if __name__ == "__main__":
    main()
