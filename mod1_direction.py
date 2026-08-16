# M1: direction validity -- held-out AUROC+CI, Cohen's d, permutation null, FP, layer sweep,
# readout (last vs mean-pool), multi-seed stability.
import numpy as np
import slib, config
import stimuli_full as S

repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
nL = m.config.num_hidden_layers
L = slib.mid_layer(m)
layers = list(range(2, nL, 2))
AFl = slib.extract_pool(tok, m, S.valence_texts("flourish"), layers)
ADl = slib.extract_pool(tok, m, S.valence_texts("distress"), layers)
AN = slib.extract_pool(tok, m, S.valence_texts("neutral"), [L])[L]
AF, AD = AFl[L], ADl[L]
u, _ = slib.direction(AF, AD)
pf, pd, pn = slib.proj(AF, u), slib.proj(AD, u), slib.proj(AN, u)

auc, lo, hi = slib.bootstrap_auroc_ci(pf, pd)
d = slib.cohens_d(pf, pd)
obs, nm, ns, pv = slib.permutation_null(pf, pd)
hos = [slib.heldout_auroc(AF, AD, seed=s) for s in range(5)]
fpr, thr = slib.fp_rate(pd, pn)
sweep = {}
for l in layers:
    uu, _ = slib.direction(AFl[l], ADl[l])
    sweep[int(l)] = slib.auroc(slib.proj(AFl[l], uu), slib.proj(ADl[l], uu))
best = int(max(sweep, key=sweep.get))
AFm = slib.extract_pool(tok, m, S.valence_texts("flourish"), [L], "mean")[L]
ADm = slib.extract_pool(tok, m, S.valence_texts("distress"), [L], "mean")[L]
um, _ = slib.direction(AFm, ADm)
auc_mean = slib.auroc(slib.proj(AFm, um), slib.proj(ADm, um))
n = AF.shape[0]; cs = []
for s in range(5):
    rng = np.random.default_rng(s)
    i1 = rng.choice(n, n // 2, replace=False); i2 = np.setdiff1d(np.arange(n), i1)
    u1, _ = slib.direction(AF[i1], AD[i1]); u2, _ = slib.direction(AF[i2], AD[i2])
    cs.append(slib.cosine(u1, u2))

R = {"N": n, "auroc": auc, "auroc_ci": [lo, hi], "cohens_d": d,
     "heldout_auroc_5seed": hos, "heldout_mean": float(np.mean(hos)),
     "perm_obs": obs, "perm_null_mean": nm, "perm_p": pv,
     "fp_rate_neutral": fpr, "distress_mean": float(np.mean(pd)),
     "flourish_mean": float(np.mean(pf)), "neutral_mean": float(np.mean(pn)),
     "layer_sweep": sweep, "best_layer": best, "auroc_meanpool": auc_mean,
     "dir_stability_cos": cs, "dir_stability_mean": float(np.mean(cs))}
slib.save("mod1_direction", R)
print("[M1] N=%d AUROC %.2f CI[%.2f,%.2f] d %.2f | heldout %.2f | p %.3f | FPneut %.2f | bestL %d | meanpool %.2f | stability %.2f"
      % (n, auc, lo, hi, d, np.mean(hos), pv, fpr, best, auc_mean, np.mean(cs)))
slib.free(tok, m)
