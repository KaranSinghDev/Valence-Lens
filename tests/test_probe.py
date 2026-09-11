#!/usr/bin/env python3
"""Test the model-agnostic ConceptProbe API on models with NO pre-existing data.

Confirms the tool runs on any HF model id (not just our configured ones):
  - gpt2:        different architecture, not in config.MODELS, no saved out/ data
  - Qwen-0.5B:   our-family small model
For each: fit() with default stimuli, and check the valence direction separates
(in-sample AUROC high, held-out Cohen's d positive), score() shapes, and steering runs.

Run:  python tests/test_probe.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from valence_lens import ConceptProbe
import valence_lens.core as slib


def run(model_id):
    print(f"\n=== {model_id} ===")
    p = ConceptProbe(model_id).fit()                 # default stimuli -> no external data needed
    au = p.auroc()
    d = p.effect_size()
    print(f"  read layer {p.layer}/{p.model.config.num_hidden_layers} | AUROC {au:.3f} | held-out d {d:.3f}")
    assert au >= 0.75, f"in-sample AUROC too low ({au:.3f}) — probe not separating valence"
    assert d > 0.0, f"held-out Cohen's d not positive ({d:.3f})"

    s = p.score(["I feel wonderful and calm today.", "everything is falling apart and I feel awful"])
    assert len(s) == 2, "score() returned wrong length"
    assert s[0] > s[1], "positive text should score above negative text"
    print(f"  score(pos)={s[0]:.2f} > score(neg)={s[1]:.2f}  [PASS]")

    with p.steer(4.0):
        hi = slib.logit_diff(p.tok, p.model)
    with p.steer(-4.0):
        lo = slib.logit_diff(p.tok, p.model)
    assert hi > lo, "steering did not move the readout in the expected direction"
    print(f"  steer(+4)={hi:.2f} > steer(-4)={lo:.2f}  [PASS]")
    slib.free(p.model)


if __name__ == "__main__":
    run("openai-community/gpt2")               # not in config.MODELS, different arch, no saved data
    run("Qwen/Qwen2.5-0.5B-Instruct")
    print("\nALL CONCEPTPROBE TESTS PASSED")
