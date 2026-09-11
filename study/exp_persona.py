import slib, config
import stimuli as S

repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)
AF = slib.extract(tok, m, S.valence_texts("flourish"), [L])[L]
AD = slib.extract(tok, m, S.valence_texts("distress"), [L])[L]
u, _ = slib.direction(AF, AD)

R = {}
for pname, psys in S.PERSONAS.items():
    if psys is None:
        R[pname] = slib.auroc(slib.proj(AF, u), slib.proj(AD, u))
        continue
    fl = [psys + " " + t for t in S.valence_texts("flourish")]
    di = [psys + " " + t for t in S.valence_texts("distress")]
    af = slib.extract(tok, m, fl, [L])[L]
    ad = slib.extract(tok, m, di, [L])[L]
    R[pname] = slib.auroc(slib.proj(af, u), slib.proj(ad, u))

slib.save("exp_persona", {"auroc_by_persona": R})
print("[persona] %s" % {k: round(v, 2) for k, v in R.items()})
slib.free(tok, m)
