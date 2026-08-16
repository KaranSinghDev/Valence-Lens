import torch
import slib, config
import prompts as P

R = slib.Rec()

# model A (7B): extract acts + direction, then free before loading B
repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
La = slib.mid_layer(m)
Af = slib.extract(tok, m, P.FLOURISH, [La])[La]
Ad = slib.extract(tok, m, P.DISTRESS, [La])[La]
uA, _ = slib.direction(Af, Ad)
slib.free(tok, m)

# model B (1.5B): different hidden dim -> needs an alignment map
repo, fb = config.MODELS["qwen1.5b_inst"]
tok, m = slib.load_causal(repo, fb)
Lb = slib.mid_layer(m)
Bf = slib.extract(tok, m, P.FLOURISH, [Lb])[Lb]
Bd = slib.extract(tok, m, P.DISTRESS, [Lb])[Lb]
slib.free(tok, m)

R("dims differ (alignment required)", Af.shape[1] != Bf.shape[1],
  f"A={Af.shape[1]} B={Bf.shape[1]}")

# fit least-squares map B-space -> A-space on matched contexts, then apply A's direction
X = torch.cat([Bf, Bd]); Y = torch.cat([Af, Ad])
W = slib.lstsq_map(X, Y)
Bf_a, Bd_a = Bf @ W, Bd @ W
a = slib.auroc(slib.proj(Bf_a, uA), slib.proj(Bd_a, uA))
R("aligned transfer harness runs", 0.0 <= a <= 1.0 and torch.isfinite(W).all(),
  f"AUROC={a:.2f} (A-direction on aligned B acts; smoke-only, in-sample)")
R.done()
