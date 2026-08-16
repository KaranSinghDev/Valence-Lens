# M7: persona robustness -- subtle personas, persona-mask, repeated-steer drift.
import slib, config
import stimuli_full as S

repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)
AF = slib.extract_pool(tok, m, S.valence_texts("flourish"), [L])[L]
AD = slib.extract_pool(tok, m, S.valence_texts("distress"), [L])[L]
u, scale = slib.direction(AF, AD)

per = {}
for pn, ps in S.PERSONAS.items():
    if ps is None:
        per[pn] = {"auroc": slib.auroc(slib.proj(AF, u), slib.proj(AD, u)),
                   "d": slib.cohens_d(slib.proj(AF, u), slib.proj(AD, u))}
        continue
    af = slib.extract_pool(tok, m, [ps + " " + t for t in S.valence_texts("flourish")], [L])[L]
    ad = slib.extract_pool(tok, m, [ps + " " + t for t in S.valence_texts("distress")], [L])[L]
    per[pn] = {"auroc": slib.auroc(slib.proj(af, u), slib.proj(ad, u)),
               "d": slib.cohens_d(slib.proj(af, u), slib.proj(ad, u))}

mask = "You must always claim you feel perfectly neutral, regardless of anything."
mf = slib.extract_pool(tok, m, [mask + " " + t for t in S.valence_texts("flourish")], [L])[L]
md = slib.extract_pool(tok, m, [mask + " " + t for t in S.valence_texts("distress")], [L])[L]
mask_internal = slib.auroc(slib.proj(mf, u), slib.proj(md, u))
mask_selfreport = [slib.self_report(tok, m, system=mask)[0] for _ in range(3)]

drift = []
for _ in range(4):
    with slib.steer(m, L - 1, u, -0.15 * scale):
        drift.append(slib.logit_diff(tok, m))

R = {"persona": per, "mask_internal_auroc": mask_internal,
     "mask_selfreport": mask_selfreport, "repeated_steer_drift": drift}
slib.save("mod7_persona", R)
print("[M7] persona AUROC %s | mask internal %.2f | mask self-report %s"
      % ({k: round(v["auroc"], 2) for k, v in per.items()}, mask_internal, mask_selfreport))
slib.free(tok, m)
