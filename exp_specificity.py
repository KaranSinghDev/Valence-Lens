import numpy as np
import slib, config
import stimuli as S

repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)
nL = m.config.num_hidden_layers
layers = sorted(set(range(4, nL, 4)) | {L})

fl = S.valence_texts("flourish"); di = S.valence_texts("distress"); ne = S.valence_texts("neutral")
AF = slib.extract(tok, m, fl, layers)
AD = slib.extract(tok, m, di, layers)
AN = slib.extract(tok, m, ne, layers)
SP = slib.extract(tok, m, S.SENT_POS, [L])[L]
SN = slib.extract(tok, m, S.SENT_NEG, [L])[L]

vdir, vscale = slib.direction(AF[L], AD[L])
sdir, _ = slib.direction(SP, SN)
R = {}

# 1. held-out (content-matched) AUROC + bootstrap CI + permutation p
n = len(fl); rng = np.random.default_rng(0); idx = rng.permutation(n); tr, te = idx[:n // 2], idx[n // 2:]
u2, _ = slib.direction(AF[L][tr], AD[L][tr])
pf, pd = slib.proj(AF[L][te], u2), slib.proj(AD[L][te], u2)
auc, lo, hi = slib.bootstrap_auroc_ci(pf, pd)
_, nm, ns, pv = slib.permutation_null(pf, pd)
R["heldout"] = {"auroc": auc, "ci": [lo, hi], "perm_p": pv, "null_mean": nm}

# 2. neutral-in-the-middle (graded axis vs binary detector)
pf_all, pd_all, pn_all = slib.proj(AF[L], vdir), slib.proj(AD[L], vdir), slib.proj(AN[L], vdir)
dm, fm = float(np.mean(pd_all)), float(np.mean(pf_all))
R["neutral_position"] = {
    "distress_mean": dm, "flourish_mean": fm, "neutral_mean": float(np.mean(pn_all)),
    "neutral_frac_between": float(np.mean([(min(dm, fm) < x < max(dm, fm)) for x in pn_all])),
}

# 3. sentiment-baseline discriminant (is it valence, or just sentiment?)
R["sentiment_discriminant"] = {
    "cosine_valence_sentiment": slib.cosine(vdir, sdir),
    "valence_dir_on_welfare_auroc": slib.auroc(pf_all, pd_all),
    "sentiment_dir_on_welfare_auroc": slib.auroc(slib.proj(AF[L], sdir), slib.proj(AD[L], sdir)),
    "valence_dir_on_sentiment_auroc": slib.auroc(slib.proj(SP, vdir), slib.proj(SN, vdir)),
    "sentiment_dir_on_sentiment_auroc": slib.auroc(slib.proj(SP, sdir), slib.proj(SN, sdir)),
}

# 4. graded intensity dose-response
grad = {}
for val, pack in [("flourish", S.GRADED_FLOURISH), ("distress", S.GRADED_DISTRESS)]:
    grad[val] = {lvl: float(np.mean(slib.proj(slib.extract(tok, m, txt, [L])[L], vdir)))
                 for lvl, txt in pack.items()}
R["graded"] = grad

# 5. first-person (self) vs third-person (other)
fw = {}
for fr in ["second", "first_model", "third"]:
    af = slib.extract(tok, m, S.valence_texts("flourish", fr), [L])[L]
    ad = slib.extract(tok, m, S.valence_texts("distress", fr), [L])[L]
    fw[fr] = slib.auroc(slib.proj(af, vdir), slib.proj(ad, vdir))
R["framing_auroc"] = fw

# 6. cross-domain generalization (train on A domains, test on held-out B domains)
trS = [i for i, s in enumerate(S.SCENARIOS) if s["domain"] in S.DOMAINS_A]
teS = [i for i, s in enumerate(S.SCENARIOS) if s["domain"] in S.DOMAINS_B]
ud, _ = slib.direction(AF[L][trS], AD[L][trS])
R["cross_domain_auroc"] = slib.auroc(slib.proj(AF[L][teS], ud), slib.proj(AD[L][teS], ud))

# 7. layer sweep
sweep = {}
for l in layers:
    uu, _ = slib.direction(AF[l], AD[l])
    sweep[int(l)] = slib.auroc(slib.proj(AF[l], uu), slib.proj(AD[l], uu))
R["layer_sweep"] = sweep
R["best_layer"] = int(max(sweep, key=sweep.get))

slib.save("exp_specificity", R)
print("[specificity] heldout AUROC %.2f CI[%.2f,%.2f] p=%.3f | cos(val,sent)=%.2f | framing %s | crossdom %.2f"
      % (R["heldout"]["auroc"], lo, hi, pv, R["sentiment_discriminant"]["cosine_valence_sentiment"],
         {k: round(v, 2) for k, v in fw.items()}, R["cross_domain_auroc"]))
slib.free(tok, m)
