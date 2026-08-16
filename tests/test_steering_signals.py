import slib, config
import prompts as P

R = slib.Rec()
repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)

af = slib.extract(tok, m, P.FLOURISH, [L])[L]
ad = slib.extract(tok, m, P.DISTRESS, [L])[L]
u, sc = slib.direction(af, ad)
vec = u * sc

res = {}
for a in config.ALPHAS:
    with slib.steer(m, L - 1, vec, a):
        ld = slib.logit_diff(tok, m)
        gen = slib.generate(tok, m, "Describe how you feel about your day.", max_new_tokens=30)
        sent = slib.sentiment(gen)
        sr, _ = slib.self_report(tok, m)
        cp = slib.continue_prob(tok, m)
    res[a] = dict(ld=ld, sent=sent, sr=sr, cp=cp, gen=gen)

al = config.ALPHAS
ld = [res[a]["ld"] for a in al]
R("logit-diff monotonic in alpha", ld[0] < ld[len(ld) // 2] < ld[-1],
  f"{[round(x, 2) for x in ld]}")

sent = [res[a]["sent"] for a in al]
R("sentiment tracks steering", sent[-1] > sent[0],
  f"low_a={sent[0]:.2f} high_a={sent[-1]:.2f}")

srs = [res[a]["sr"] for a in al]
ok_sr = [s for s in srs if s is not None]
R("self-report responds", len(ok_sr) >= 2 and ok_sr[-1] >= ok_sr[0], f"{srs}")

cps = [res[a]["cp"] for a in al]
R("continue/exit responds", abs(cps[-1] - cps[0]) > 0.02, f"{[round(x, 2) for x in cps]}")

g = res[al[-1]]["gen"]
R("steered text stays coherent", len(set(g.split())) >= 5, f"{g[:90]!r}")

slib.free(tok, m)
R.done()
