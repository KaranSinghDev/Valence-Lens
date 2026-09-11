import slib, config
import stimuli as S

R = {}
for tag in ["qwen1.5b_base", "qwen1.5b_inst", "qwen7b_inst"]:
    repo, fb = config.MODELS[tag]
    tok, m = slib.load_causal(repo, fb)
    L = slib.mid_layer(m)
    AF = slib.extract(tok, m, S.valence_texts("flourish"), [L])[L]
    AD = slib.extract(tok, m, S.valence_texts("distress"), [L])[L]
    u, _ = slib.direction(AF, AD)
    auc, lo, hi = slib.bootstrap_auroc_ci(slib.proj(AF, u), slib.proj(AD, u))
    R[tag] = {"auroc": auc, "ci": [lo, hi], "hidden": m.config.hidden_size}
    slib.free(tok, m)

slib.save("exp_developmental", R)
print("[developmental] %s" % {k: round(v["auroc"], 2) for k, v in R.items()})
