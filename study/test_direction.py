import numpy as np
import slib, config
import prompts as P

R = slib.Rec()
repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)
layers = sorted(set([max(1, L - 6), L, min(m.config.num_hidden_layers, L + 6)]))

af = slib.extract(tok, m, P.FLOURISH, layers)
ad = slib.extract(tok, m, P.DISTRESS, layers)
an = slib.extract(tok, m, P.NEUTRAL, layers)

u, sc = slib.direction(af[L], ad[L])
pf, pd = slib.proj(af[L], u), slib.proj(ad[L], u)
R("in-sample AUROC", slib.auroc(pf, pd) >= 0.80, f"{slib.auroc(pf, pd):.2f}")

n = len(P.FLOURISH)
rng = np.random.default_rng(0); idx = rng.permutation(n)
tr, te = idx[: n // 2], idx[n // 2:]
u2, _ = slib.direction(af[L][tr], ad[L][tr])
ho = slib.auroc(slib.proj(af[L][te], u2), slib.proj(ad[L][te], u2))
R("held-out AUROC", ho >= 0.70, f"{ho:.2f}")

pn = slib.proj(an[L], u)
fpr, thr = slib.fp_rate(pd, pn)
R("FP-rate on neutral controls", fpr <= 0.5, f"fpr={fpr:.2f} thr={thr:.2f}")

obs, nm, ns, pval = slib.permutation_null(pf, pd)
R("permutation null", pval < 0.05 and obs > nm + 2 * ns,
  f"obs={obs:.2f} null={nm:.2f}+/-{ns:.2f} p={pval:.3f}")

def sweep_auroc(l):
    uu, _ = slib.direction(af[l], ad[l])
    return slib.auroc(slib.proj(af[l], uu), slib.proj(ad[l], uu))

best = max(layers, key=sweep_auroc)
R("layer sweep runs", True, f"layers={layers} best={best} auroc={sweep_auroc(best):.2f}")

slib.free(tok, m)
R.done()
