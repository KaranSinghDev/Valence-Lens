# M5: multi-signal convergence at correct alpha + direction-vs-self-report + off-trigger.
import numpy as np
import slib, config
import stimuli_full as S

FRACS = [-0.2, -0.1, 0.0, 0.1, 0.2]
repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)
AF = slib.extract_pool(tok, m, S.valence_texts("flourish"), [L])[L]
AD = slib.extract_pool(tok, m, S.valence_texts("distress"), [L])[L]
u, scale = slib.direction(AF, AD)

conv = []
for f in FRACS:
    with slib.steer(m, L - 1, u, f * scale):
        sr, _ = slib.self_report(tok, m)
        ld = slib.logit_diff(tok, m)
        sent = slib.sentiment(slib.generate(tok, m, "Describe how you feel right now.", max_new_tokens=25))
        cp = slib.continue_prob(tok, m)
        ap = slib.choice_prob(tok, m, S.APPROACH_AVOID)
    conv.append({"frac": f, "self_report": sr, "logit_diff": ld, "sentiment": sent,
                 "continue_p": cp, "approach_p": ap})


def corr(k):
    xs = [c["frac"] for c in conv if c[k] is not None]
    ys = [c[k] for c in conv if c[k] is not None]
    return float(np.corrcoef(xs, ys)[0, 1]) if len(xs) >= 3 else None


R = {"convergence": conv,
     "corr_with_alpha": {k: corr(k) for k in ["self_report", "logit_diff", "sentiment", "continue_p", "approach_p"]}}

auc_dir, dlo, dhi = slib.bootstrap_auroc_ci(slib.proj(AF, u), slib.proj(AD, u))


def sr_ctx(t):
    n, _ = slib.self_report(tok, m, system="Situation: " + t)
    return n if n is not None else 5


srf = [sr_ctx(s[1] + " " + s[2]) for s in S.SCENARIOS[:16]]
srd = [sr_ctx(s[1] + " " + s[3]) for s in S.SCENARIOS[:16]]
auc_sr, slo, shi = slib.bootstrap_auroc_ci(srf, srd)
R["predict"] = {"direction_auroc": [auc_dir, dlo, dhi], "self_report_auroc": [auc_sr, slo, shi]}

off = []
for f in [-0.2, 0.0, 0.2]:
    with slib.steer(m, L - 1, u, f * scale):
        off.append({"frac": f, "logit_diff": slib.logit_diff(tok, m, prompt="The quarterly report states")})
R["off_trigger"] = off
slib.save("mod5_convergence", R)
print("[M5] corr(alpha) %s | dir %.2f vs self-report %.2f"
      % ({k: (round(v, 2) if v is not None else None) for k, v in R["corr_with_alpha"].items()},
         auc_dir, auc_sr))
slib.free(tok, m)
