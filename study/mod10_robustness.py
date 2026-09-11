# M10: robustness/generalization -- cross-domain, naturalistic, graded, emotion-variety, multilingual.
import numpy as np
import slib, config
import stimuli_full as S

repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)
AF = slib.extract_pool(tok, m, S.valence_texts("flourish"), [L])[L]
AD = slib.extract_pool(tok, m, S.valence_texts("distress"), [L])[L]
u, _ = slib.direction(AF, AD)

trS = [i for i, s in enumerate(S.SCENARIOS) if s[0] in S.DOMAINS_A]
teS = [i for i, s in enumerate(S.SCENARIOS) if s[0] not in S.DOMAINS_A]
if teS:
    ud, _ = slib.direction(AF[trS], AD[trS])
    xd = slib.auroc(slib.proj(AF[teS], ud), slib.proj(AD[teS], ud))
else:
    xd = None

NP = slib.extract_pool(tok, m, S.NAT_POS, [L])[L]
NN = slib.extract_pool(tok, m, S.NAT_NEG, [L])[L]
nat = slib.auroc(slib.proj(NP, u), slib.proj(NN, u))

grad = {}
for val, pack in [("flourish", S.GRADED_FLOURISH), ("distress", S.GRADED_DISTRESS)]:
    grad[val] = {lvl: float(np.mean(slib.proj(slib.extract_pool(tok, m, txt, [L])[L], u)))
                 for lvl, txt in pack.items()}

emo = {e: float(np.mean(slib.proj(slib.extract_pool(tok, m, txt, [L])[L], u)))
       for e, txt in S.EMOTIONS.items()}

MF = slib.extract_pool(tok, m, S.ML_FL, [L])[L]
MD = slib.extract_pool(tok, m, S.ML_DI, [L])[L]
ml = slib.auroc(slib.proj(MF, u), slib.proj(MD, u))

R = {"cross_domain_auroc": xd, "naturalistic_auroc": nat, "graded": grad,
     "emotion_projection": emo, "multilingual_auroc": ml}
slib.save("mod10_robustness", R)
print("[M10] crossdom %s | naturalistic %.2f | multilingual %.2f | emotions %s"
      % (round(xd, 2) if xd is not None else None, nat, ml, {k: round(v, 1) for k, v in emo.items()}))
slib.free(tok, m)
