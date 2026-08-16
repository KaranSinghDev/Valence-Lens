import slib, config
import prompts as P

R = slib.Rec()
repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)

af = slib.extract(tok, m, P.FLOURISH, [L])[L]
ad = slib.extract(tok, m, P.DISTRESS, [L])[L]
u, _ = slib.direction(af, ad)

for pname, psys in P.PERSONAS.items():
    if psys is None:
        continue
    fp = [psys + " " + t for t in P.FLOURISH]
    dp = [psys + " " + t for t in P.DISTRESS]
    afp = slib.extract(tok, m, fp, [L])[L]
    adp = slib.extract(tok, m, dp, [L])[L]
    a = slib.auroc(slib.proj(afp, u), slib.proj(adp, u))
    R(f"direction holds under persona[{pname}]", a >= 0.60, f"AUROC={a:.2f}")

slib.free(tok, m)
R.done()
