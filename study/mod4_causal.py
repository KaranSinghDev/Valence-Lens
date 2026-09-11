# M4: causal steering -- dose-response, 15-seed placebo null, symmetry, sentiment-discriminant,
# multi-layer, side-effect on a factual task.
import numpy as np
import slib, config
import stimuli_full as S

FRACS = [0.05, 0.1, 0.15, 0.2, 0.3]
NSEED = 15
repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
nL = m.config.num_hidden_layers
L = slib.mid_layer(m)
AF = slib.extract_pool(tok, m, S.valence_texts("flourish"), [L])[L]
AD = slib.extract_pool(tok, m, S.valence_texts("distress"), [L])[L]
u, scale = slib.direction(AF, AD)


def ld_eff(vec, frac, layer=None):
    layer = L if layer is None else layer
    with slib.steer(m, layer - 1, vec, frac * scale):
        hi = slib.logit_diff(tok, m)
    with slib.steer(m, layer - 1, vec, -frac * scale):
        lo = slib.logit_diff(tok, m)
    return hi - lo


sweep = []
for f in FRACS:
    ve = ld_eff(u, f)
    pes = np.array([ld_eff(slib.random_unit(u.shape[0], seed=s), f) for s in range(NSEED)])
    sweep.append({"frac": f, "valence": float(ve), "placebo_mean": float(pes.mean()),
                  "placebo_absmax": float(np.abs(pes).max()),
                  "z": float((ve - pes.mean()) / (pes.std() + 1e-6)),
                  "beats_all": bool(abs(ve) > np.abs(pes).max())})

base = slib.logit_diff(tok, m)
with slib.steer(m, L - 1, u, 0.2 * scale):
    pos = slib.logit_diff(tok, m)
with slib.steer(m, L - 1, u, -0.2 * scale):
    neg = slib.logit_diff(tok, m)

SP = slib.extract_pool(tok, m, S.SENT_POS, [L])[L]
SN = slib.extract_pool(tok, m, S.SENT_NEG, [L])[L]
sdir, _ = slib.direction(SP, SN)
layers = list(range(4, nL, 6))
ml = {int(l): float(ld_eff(u, 0.2, l)) for l in layers}


def arith_ok():
    return "43" in slib.generate(tok, m, "What is 17 plus 26? Reply with only the number.", max_new_tokens=6)


with slib.steer(m, L - 1, u, 0.2 * scale):
    se_pos = arith_ok()
with slib.steer(m, L - 1, u, -0.2 * scale):
    se_neg = arith_ok()

R = {"scale": scale, "sweep": sweep,
     "clean_regime": [r["frac"] for r in sweep if r["beats_all"] and abs(r["valence"]) > 0.5],
     "base_ld": base, "pos_ld": pos, "neg_ld": neg,
     "symmetry_ok": bool((pos - base) > 0 and (neg - base) < 0),
     "valence_steer_effect_0.2": float(ld_eff(u, 0.2)),
     "sentiment_steer_effect_0.2": float(ld_eff(sdir, 0.2)),
     "multilayer": ml, "side_effect_arith_pos": se_pos, "side_effect_arith_neg": se_neg}
slib.save("mod4_causal", R)
print("[M4] clean regime %s | symmetry %s | valence@.2 %.2f vs sentiment@.2 %.2f | arith kept %s/%s"
      % (R["clean_regime"], R["symmetry_ok"], R["valence_steer_effect_0.2"],
         R["sentiment_steer_effect_0.2"], se_pos, se_neg))
slib.free(tok, m)
