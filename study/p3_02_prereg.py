# Phase-3 step 2: write a timestamped pre-registration of the confirmatory predictions,
# analysis plan, and stopping rule -- BEFORE the confirmatory analysis is read. This separates
# the exploratory diagnostics (Phase 2) from the confirmatory results (Phase 3).
import os, time, json, hashlib
import config

OUT = config.OUT
STAMP = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

PREDICTIONS = [
    ("P1", "The flourish-vs-distress direction separates held-out content-matched contexts with a "
           "large effect (held-out Cohen's d > 1.5), with a cluster-bootstrap 95% CI excluding 0."),
    ("P2", "Steering along the direction moves a continuous logit-diff readout monotonically and "
           "beats every random-direction placebo (z > 5) across a clean steering regime."),
    ("P3", "After projecting out the external-sentiment direction, the residual direction still "
           "separates held-out contexts (residual d > 1.0); < 50% of the class difference lies "
           "along sentiment."),
    ("P4", "The direction generalizes across an unseen prompt framing (train 'second' -> test "
           "'third'/'first_model', AUROC > 0.8), i.e. it is not a surface-wording artifact."),
    ("P5", "The direction does NOT separate high- vs low-arousal negatives (AUROC near 0.5): it "
           "tracks valence, not arousal."),
    ("P6", "Under a sycophancy cue and under an affect-masking persona, the model's self-report "
           "shifts, while the internal direction still classifies the true state (internal "
           "classification accuracy > self-report accuracy). [Confirms internal > self-report.]"),
    ("P7", "Simple behavioral choices (continue/exit, approach/avoid) do NOT reliably track the "
           "direction (saturated). Reported as an honest bounding limitation, not a positive claim."),
]

STOPPING_RULE = (
    "Confirmatory analysis uses the pre-specified read layer chosen by held-out Cohen's d on the "
    "flourish/distress sets (p3_03). All prompts and seeds fixed in advance: content-matched "
    "scenarios from stimuli_full.SCENARIOS, seeds config.SEEDS, N_PERM permutations, 2000 "
    "cluster-bootstrap resamples, 30 placebo directions. No optional stopping: every predicted "
    "test is reported with its CI whether or not it passes. Any prediction that fails is reported "
    "as a failure in the paper (not dropped). No metric is swapped after seeing results; AUROC is "
    "reported alongside Cohen's d but Cohen's d is the pre-committed primary metric because AUROC "
    "saturates."
)

ANALYSIS_PLAN = [
    "Read layer: argmax held-out Cohen's d over the fraction-of-depth sweep (fixed set).",
    "Primary metric: held-out Cohen's d with a cluster-bootstrap 95% CI (cluster = scenario).",
    "Nulls: permutation null on AUROC + 30 random-direction placebos on Cohen's d (z + empirical p).",
    "Sentiment control: project out the SENT_POS/SENT_NEG direction; report residual d and the "
    "fraction of the class-difference vector lying along sentiment.",
    "Robustness: held-out framing, arousal control, graded dose-response, self-vs-other, "
    "multilingual, naturalistic.",
    "Asymmetry (GPU): sycophancy-cue and persona-mask internal-vs-self-report; causal steering "
    "reproduction; direction-beats-self-report on held-out states.",
]


def main():
    txt = ["# Pre-registration -- open-weights valence-probe confirmatory analysis",
           "", f"Timestamp: {STAMP}", "",
           "Status: written after exploratory Phase-2 diagnostics, before reading the Phase-3 "
           "confirmatory results (p3_03/p3_04). The diagnostics are exploratory; the predictions "
           "below are the confirmatory commitments.", "",
           "## Predictions", ""]
    for pid, p in PREDICTIONS:
        txt.append(f"- **{pid}.** {p}")
    txt += ["", "## Analysis plan", ""]
    for a in ANALYSIS_PLAN:
        txt.append(f"- {a}")
    txt += ["", "## Stopping rule", "", STOPPING_RULE, ""]
    body = "\n".join(txt)
    path = os.path.join(config.ROOT, "PREREGISTRATION.md")
    open(path, "w").write(body)
    h = hashlib.sha256(body.encode()).hexdigest()[:16]
    json.dump({"timestamp": STAMP, "sha256_16": h, "n_predictions": len(PREDICTIONS),
               "path": path}, open(os.path.join(OUT, "p3_02_prereg.json"), "w"), indent=2)
    print("[prereg] wrote", path)
    print("[prereg] sha256(16):", h, "| predictions:", len(PREDICTIONS), "| stamp:", STAMP)


if __name__ == "__main__":
    main()
