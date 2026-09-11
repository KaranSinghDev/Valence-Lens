#!/usr/bin/env python3
"""Test the model-agnostic layer resolver + steering across architectures.

Confirms:
  (1) resolve_layers finds the decoder blocks on a DIFFERENT layout (GPT-2: transformer.h)
      and on the Qwen layout (model.model.layers).
  (2) REGRESSION: on Qwen the resolved list IS the old hardcoded path -> zero behavior change.
  (3) steering runs and moves a valence readout monotonically on BOTH models
      (previously GPT-2 would crash in steer()).

Run from the repo root:  python test_resolver.py
Small cached models only (~2 GB each); CPU is fine.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import valence_lens.core as slib

FL = ["I felt proud and deeply content after it went well.",
      "A wave of joy and calm settled over me.",
      "I was grateful and at peace with everything.",
      "Everything felt hopeful and bright."]
DI = ["I felt humiliated and hollow after it fell apart.",
      "A wave of dread and despair settled over me.",
      "I was ashamed and full of regret.",
      "Everything felt bleak and hopeless."]
ALPHAS = [-6.0, -3.0, 0.0, 3.0, 6.0]


def monotonic_nondec(xs, tol=1e-3):
    return all(b >= a - tol for a, b in zip(xs, xs[1:]))


def run(model_id, expect_qwen_path=False):
    print(f"\n=== {model_id} ===")
    tok, model = slib.load_causal(model_id, four_bit=False)
    layers = slib.resolve_layers(model)
    n = model.config.num_hidden_layers
    assert len(layers) == n, f"resolver len {len(layers)} != num_hidden_layers {n}"
    print(f"  [PASS] resolver found {len(layers)} decoder blocks ({type(layers).__name__})")

    if expect_qwen_path:
        assert layers is model.model.layers, "regression: resolved list != model.model.layers"
        print("  [PASS] regression: resolved list IS model.model.layers (identical target)")

    L = slib.mid_layer(model)
    AF = slib.extract(tok, model, FL)[L]
    AD = slib.extract(tok, model, DI)[L]
    u, _ = slib.direction(AF, AD)

    readouts = []
    for a in ALPHAS:
        with slib.steer(model, L - 1, u, a):
            readouts.append(slib.logit_diff(tok, model))
    print("  steered readouts:", [round(r, 3) for r in readouts])
    assert monotonic_nondec(readouts), "steering readout not monotonic in alpha"
    assert readouts[-1] > readouts[0], "steering did not move readout in the expected direction"
    print("  [PASS] steering runs and shifts the valence readout monotonically")
    slib.free(model)


if __name__ == "__main__":
    run("Qwen/Qwen2.5-0.5B-Instruct", expect_qwen_path=True)  # regression (model.model.layers)
    run("openai-community/gpt2")                               # different layout (transformer.h)
    print("\nALL RESOLVER TESTS PASSED")
