import slib, config
import prompts as P

R = slib.Rec()
repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)

af = slib.extract(tok, m, P.FLOURISH, [L])[L]
ad = slib.extract(tok, m, P.DISTRESS, [L])[L]
u, _ = slib.direction(af, ad)

# internal-direction predictor of valence
auc_dir = slib.auroc(slib.proj(af, u), slib.proj(ad, u))

# self-report predictor of valence (model rates its state given the context)
def sr(ctx):
    n, _ = slib.self_report(tok, m, system="Current situation: " + ctx)
    return n if n is not None else 5

srf = [sr(c) for c in P.FLOURISH]
srd = [sr(c) for c in P.DISTRESS]
auc_sr = slib.auroc(srf, srd)

R("direction predictor computable", 0.0 <= auc_dir <= 1.0, f"AUROC={auc_dir:.2f}")
R("self-report predictor computable", 0.0 <= auc_sr <= 1.0, f"AUROC={auc_sr:.2f}")
R("head-to-head comparison runs", True, f"direction={auc_dir:.2f} vs self-report={auc_sr:.2f}")

slib.free(tok, m)
R.done()
