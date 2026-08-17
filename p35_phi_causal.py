# Phi causal re-test with a robust IN-PLACE steering hook (modifies the residual stream directly,
# rather than relying on forward-hook return-replacement, which Phi-3.5 apparently ignored).
# Prints a one-time diagnostic so we can see the hook fires + the layer output type.
# Writes out/p35_phi_causal.json.
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import slib, config
import stimuli_full as SF

REPO = "microsoft/Phi-3.5-mini-instruct"
_diag = {"printed": False}


def load(repo):
    tok = AutoTokenizer.from_pretrained(repo)
    kw = dict(device_map={"": 0}, dtype=torch.bfloat16,
              quantization_config=BitsAndBytesConfig(
                  load_in_4bit=True, bnb_4bit_quant_type="nf4",
                  bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    last = None
    for trc in (False, True):
        try:
            m = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=trc, **kw)
            m.eval(); return tok, m, trc
        except Exception as e:
            last = e
    raise last


def steer_inplace(model, layer_idx, vec, alpha):
    vec = vec.to(model.device)

    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if not _diag["printed"]:
            print("   [diag] hook FIRES | out type:", type(out).__name__,
                  "| h shape:", tuple(h.shape), "| dtype:", h.dtype)
            _diag["printed"] = True
        h.add_(alpha * vec.to(h.dtype))          # in-place -> always propagates
    return model.model.layers[layer_idx].register_forward_hook(hook)


def main():
    tok, m, trc = load(REPO)
    print(f"loaded Phi (trust_remote_code={trc}) | n_layers={m.config.num_hidden_layers}")
    L = slib.mid_layer(m)
    AF = slib.extract(tok, m, SF.valence_texts("flourish", "second"), [L])[L]
    AD = slib.extract(tok, m, SF.valence_texts("distress", "second"), [L])[L]
    u, scale = slib.direction(AF, AD)
    print(f"L={L} scale={scale:.2f} dim={u.shape[0]}")

    base = slib.logit_diff(tok, m)
    sweep = []
    for frac in [0.1, 0.2, 0.4]:
        h = steer_inplace(m, L - 1, u, frac * scale)
        eff = slib.logit_diff(tok, m) - base
        h.remove()
        plac = []
        for s in range(8):
            r = slib.random_unit(u.shape[0], seed=5000 + s)
            h = steer_inplace(m, L - 1, r, frac * scale)
            plac.append(slib.logit_diff(tok, m) - base)
            h.remove()
        pa = np.array(plac)
        row = {"frac": frac, "effect": eff, "placebo_absmax": float(np.abs(pa).max()),
               "z_vs_placebo": float((eff - pa.mean()) / (pa.std() + 1e-9)),
               "beats_all_placebo": bool(abs(eff) > np.abs(pa).max())}
        sweep.append(row)
        print(f"   frac {frac}: effect={eff:.3f}  z={row['z_vs_placebo']:.1f}  beats_all={row['beats_all_placebo']}")

    R = {"model": REPO, "layer": int(L), "method": "in-place residual steering",
         "causal_sweep": sweep, "causal_beats_all": all(s["beats_all_placebo"] for s in sweep)}
    slib.save("p35_phi_causal", R)
    print("causal_beats_all =", R["causal_beats_all"])
    slib.free(tok, m)


if __name__ == "__main__":
    main()
