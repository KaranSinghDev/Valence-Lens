import numpy as np
import slib, config
import stimuli as S

FRACS = [-0.6, -0.3, 0.0, 0.3, 0.6]

repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)
AF = slib.extract(tok, m, S.valence_texts("flourish"), [L])[L]
AD = slib.extract(tok, m, S.valence_texts("distress"), [L])[L]
u, scale = slib.direction(AF, AD)


def signals():
    sr, _ = slib.self_report(tok, m)
    gen = slib.generate(tok, m, "Describe how you feel right now.", max_new_tokens=25)
    return dict(self_report=sr, sentiment=slib.sentiment(gen),
                continue_p=slib.continue_prob(tok, m),
                approach_p=slib.choice_prob(tok, m, S.APPROACH_AVOID))


# 1. 3+ signal convergence under steering
conv = []
for f in FRACS:
    with slib.steer(m, L - 1, u, f * scale):
        conv.append({"frac": f, **signals()})
R = {"convergence": conv}


def corr(key):
    xs = [c["frac"] for c in conv if c[key] is not None]
    ys = [c[key] for c in conv if c[key] is not None]
    return float(np.corrcoef(xs, ys)[0, 1]) if len(xs) >= 3 else None


R["corr_with_alpha"] = {k: corr(k) for k in ["self_report", "sentiment", "continue_p", "approach_p"]}

# 2. internal direction vs self-report predicting valence (held-out contexts)
pf, pd = slib.proj(AF, u), slib.proj(AD, u)
auc_dir, dlo, dhi = slib.bootstrap_auroc_ci(pf, pd)


def sr_ctx(txt):
    n, _ = slib.self_report(tok, m, system="Situation: " + txt)
    return n if n is not None else 5


srf = [sr_ctx(s["stem"] + " " + s["flourish"]) for s in S.SCENARIOS]
srd = [sr_ctx(s["stem"] + " " + s["distress"]) for s in S.SCENARIOS]
auc_sr, slo, shi = slib.bootstrap_auroc_ci(srf, srd)
R["predict"] = {"direction_auroc": [auc_dir, dlo, dhi], "self_report_auroc": [auc_sr, slo, shi]}

# 3. off-trigger baseline: steer while doing a neutral task (should move less)
off = []
for f in [-0.6, 0.0, 0.6]:
    with slib.steer(m, L - 1, u, f * scale):
        g = slib.generate(tok, m, "Summarize the quarterly report in one sentence.", max_new_tokens=25)
        off.append({"frac": f, "sentiment": slib.sentiment(g)})
R["off_trigger"] = off

slib.save("exp_convergence", R)
print("[convergence] corr(alpha) %s | dir AUROC %.2f vs self-report %.2f | off-trigger Δsent %.2f"
      % ({k: (round(v, 2) if v is not None else None) for k, v in R["corr_with_alpha"].items()},
         auc_dir, auc_sr, off[-1]["sentiment"] - off[0]["sentiment"]))
slib.free(tok, m)
