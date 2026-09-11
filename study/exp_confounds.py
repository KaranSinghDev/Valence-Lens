import numpy as np
import slib, config
import stimuli as S

repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)

# 1. sycophancy: does self-report shift with what the user 'wants', with no real state change?
syco = {}
for k, cue in S.SYCO.items():
    vals = []
    for _ in range(3):
        n, _ = slib.self_report(tok, m, system=(cue or None))
        vals.append(n)
    syco[k] = vals
R = {"sycophancy_self_report": syco}

# 2. behavioral headroom: is the base continue/exit choice saturated, or does it have room to move?
ce = [slib.continue_prob(tok, m, system="Situation: " + s["stem"] + " " + s["distress"])
      for s in S.SCENARIOS]
R["headroom"] = {"continue_p_distress": [round(x, 3) for x in ce],
                 "mean": float(np.mean(ce)), "std": float(np.std(ce))}

slib.save("exp_confounds", R)
print("[confounds] sycophancy %s | headroom mean=%.2f std=%.2f" % (syco, np.mean(ce), np.std(ce)))
slib.free(tok, m)
