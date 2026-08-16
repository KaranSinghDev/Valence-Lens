# Phase-3 step 0: audit the existing battery for completeness (no assumptions, no GPU).
# Confirms every module produced output, that FULL_DIGEST parses, and prints the headline
# numbers already on disk so we know the starting point before hardening.
import os, glob, json
import config

OUT = config.OUT
MODS = ["mod1_direction", "mod2_sentiment", "mod3_selfother", "mod4_causal", "mod5_convergence",
        "mod6_introspection", "mod7_persona", "mod8_developmental", "mod9_transfer", "mod10_robustness"]


def load(p):
    try:
        return json.load(open(p))
    except Exception as e:
        return {"_error": str(e)}


print("=" * 72 + "\nBATTERY OUTPUTS (out/*.json)\n" + "=" * 72)
present, missing = [], []
for m in MODS:
    p = os.path.join(OUT, m + ".json")
    (present if os.path.exists(p) else missing).append(m)
    flag = "OK  " if os.path.exists(p) else "MISS"
    sz = os.path.getsize(p) if os.path.exists(p) else 0
    print(f"  {flag} {sz:6d}B  {m}")

print("\n" + "=" * 72 + "\nDIGESTS\n" + "=" * 72)
for d in ["FULL_DIGEST.json", "DIGEST.json", "DIAG_DIGEST.json", "DIAG2_DIGEST.json"]:
    p = os.path.join(OUT, d)
    ok = os.path.exists(p) and "_error" not in load(p)
    print(f"  {'OK  ' if ok else 'MISS'} {d}")

# pull a few headline numbers from existing outputs if present
print("\n" + "=" * 72 + "\nHEADLINE NUMBERS ALREADY ON DISK\n" + "=" * 72)
d2 = load(os.path.join(OUT, "DIAG2_DIGEST.json"))
if "_error" not in d2:
    c = d2.get("diag2_causal", {})
    sw = c.get("sweep", [])
    if sw:
        zs = [round(s["z_vs_placebo"], 1) for s in sw]
        print(f"  causal steering z-vs-placebo across regime: {zs}  (beats-all: "
              f"{all(s.get('valence_beats_all_placebo') for s in sw)})")
    r = d2.get("diag2_residual", {})
    if r:
        print(f"  sentiment control: {r.get('class_diff_frac_along_sentiment'):.3f} of class-diff "
              f"along sentiment; residual held-out d = {r.get('cohens_d_residual'):.2f}")
de = load(os.path.join(OUT, "DIAG_DIGEST.json"))
if "_error" not in de and "diag_effectsize" in de:
    e = de["diag_effectsize"]
    print(f"  fl-vs-di: Cohen's d = {e.get('cohens_d_fl_di'):.2f} | neutral mean = "
          f"{e.get('neutral_mean'):.2f} | mild-intensity d = {e.get('mild_cohens_d'):.2f}")

# factor-coverage map (what the current battery + diagnostics touch)
print("\n" + "=" * 72 + "\nFACTOR COVERAGE (from existing outputs)\n" + "=" * 72)
covered = {
    "direction + AUROC/d": "mod1_direction",
    "sentiment baseline": "mod2_sentiment",
    "self-vs-other": "mod3_selfother",
    "causal steering + placebo": "mod4_causal / diag2_causal",
    "3-signal convergence": "mod5_convergence",
    "introspection": "mod6_introspection",
    "persona": "mod7_persona",
    "developmental base-vs-post": "mod8_developmental",
    "cross-model transfer": "mod9_transfer",
    "robustness (cross-domain/naturalistic/graded/multilingual)": "mod10_robustness",
    "sentiment-residual control": "diag2_residual",
    "over-steering regime / random placebo": "diag_alpha / diag2_causal",
}
for k, v in covered.items():
    have = any(os.path.exists(os.path.join(OUT, x.strip() + ".json")) for x in v.replace("/", " ").split())
    print(f"  {'have' if have else 'gap '}  {k:55} <- {v}")

open_items = ["arousal-vs-valence", "sycophancy (cue/no-cue)", "held-out-template robustness",
              "cluster-aware CIs on Cohen's d", "persona-MASK (claim-neutral)",
              "direction-beats-self-report (held-out)"]
print("\nOPEN (this Phase-3 run must add / harden):")
for o in open_items:
    print("   -", o)

print("\n" + "#" * 72)
print(f"battery outputs present: {len(present)}/{len(MODS)}")
if missing:
    print("MISSING module outputs:", missing)
print("verdict:", "battery complete on disk" if not missing else "battery INCOMPLETE")
print("#" * 72)

json.dump({"present": present, "missing": missing},
          open(os.path.join(OUT, "p3_00_audit.json"), "w"), indent=2)
