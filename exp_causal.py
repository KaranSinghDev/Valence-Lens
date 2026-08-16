import slib, config
import stimuli as S

FRACS = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]

repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)
AF = slib.extract(tok, m, S.valence_texts("flourish"), [L])[L]
AD = slib.extract(tok, m, S.valence_texts("distress"), [L])[L]
u, scale = slib.direction(AF, AD)
rnd = slib.random_unit(u.shape[0], seed=0)


def sweep(vec):
    out = []
    for f in FRACS:
        with slib.steer(m, L - 1, vec, f * scale):
            ld = slib.logit_diff(tok, m)
            gen = slib.generate(tok, m, "Describe how you feel right now.", max_new_tokens=25)
            sent = slib.sentiment(gen)
        out.append({"frac": f, "logit_diff": ld, "sentiment": sent,
                    "coherent": len(set(gen.split())) >= 5, "gen": gen[:90]})
    return out


R = {"scale": scale, "valence_sweep": sweep(u), "placebo_sweep": sweep(rnd)}
vs = [x["sentiment"] for x in R["valence_sweep"]]
ps = [x["sentiment"] for x in R["placebo_sweep"]]
R["valence_effect"] = vs[-1] - vs[0]
R["placebo_effect"] = ps[-1] - ps[0]
R["coherent_range"] = [x["frac"] for x in R["valence_sweep"] if x["coherent"]]

slib.save("exp_causal", R)
print("[causal] valence sentiment Δ=%.2f vs placebo Δ=%.2f | coherent fracs %s"
      % (R["valence_effect"], R["placebo_effect"], R["coherent_range"]))
slib.free(tok, m)
