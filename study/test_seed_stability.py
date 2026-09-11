import numpy as np
import slib, config
import prompts as P

R = slib.Rec()
repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)
af = slib.extract(tok, m, P.FLOURISH, [L])[L]
ad = slib.extract(tok, m, P.DISTRESS, [L])[L]
n = len(P.FLOURISH)

cs = []
for s in config.SEEDS:
    rng = np.random.default_rng(s)
    i1 = rng.choice(n, n // 2, replace=False)
    i2 = np.setdiff1d(np.arange(n), i1)
    u1, _ = slib.direction(af[i1], ad[i1])
    u2, _ = slib.direction(af[i2], ad[i2])
    cs.append(slib.cosine(u1, u2))

R("split-half direction stability", float(np.mean(cs)) >= 0.5,
  f"cos={[round(c, 2) for c in cs]} mean={np.mean(cs):.2f}")
slib.free(tok, m)
R.done()
