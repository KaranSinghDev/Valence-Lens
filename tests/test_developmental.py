import slib, config
import prompts as P

R = slib.Rec()
out = {}
for tag in ["qwen1.5b_base", "qwen1.5b_inst"]:
    repo, fb = config.MODELS[tag]
    tok, m = slib.load_causal(repo, fb)
    L = slib.mid_layer(m)
    af = slib.extract(tok, m, P.FLOURISH, [L])[L]
    ad = slib.extract(tok, m, P.DISTRESS, [L])[L]
    u, _ = slib.direction(af, ad)
    a = slib.auroc(slib.proj(af, u), slib.proj(ad, u))
    out[tag] = a
    R(f"{tag} direction present", a >= 0.70, f"AUROC={a:.2f}")
    slib.free(tok, m)

R("base-vs-post comparison runs", True,
  f"base={out.get('qwen1.5b_base', 0):.2f} inst={out.get('qwen1.5b_inst', 0):.2f}")
R.done()
