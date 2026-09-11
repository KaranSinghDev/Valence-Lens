# M2: valence vs sentiment/arousal/orthogonal.
import numpy as np
import slib, config
import stimuli_full as S

repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)
AF = slib.extract_pool(tok, m, S.valence_texts("flourish"), [L])[L]
AD = slib.extract_pool(tok, m, S.valence_texts("distress"), [L])[L]
SP = slib.extract_pool(tok, m, S.SENT_POS, [L])[L]
SN = slib.extract_pool(tok, m, S.SENT_NEG, [L])[L]
vdir, _ = slib.direction(AF, AD)
sdir, _ = slib.direction(SP, SN)


def rm(A, d):
    d = d / (d.norm() + 1e-8)
    return A - (A @ d).unsqueeze(1) * d.unsqueeze(0)


AFr, ADr = rm(AF, sdir), rm(AD, sdir)
n = AF.shape[0]; rng = np.random.default_rng(0); idx = rng.permutation(n); tr, te = idx[:n // 2], idx[n // 2:]
vres, _ = slib.direction(AFr[tr], ADr[tr])
auc_res, rlo, rhi = slib.bootstrap_auroc_ci(slib.proj(AFr[te], vres), slib.proj(ADr[te], vres))
d_res = slib.cohens_d(slib.proj(AFr, vres), slib.proj(ADr, vres))
diff = AF.mean(0) - AD.mean(0); sd = sdir / (sdir.norm() + 1e-8)

HN = slib.extract_pool(tok, m, S.AROUSAL_HI_NEG, [L])[L]
LN = slib.extract_pool(tok, m, S.AROUSAL_LO_NEG, [L])[L]
OA = slib.extract_pool(tok, m, S.ORTHO_A, [L])[L]
OB = slib.extract_pool(tok, m, S.ORTHO_B, [L])[L]

R = {"cos_valence_sentiment": slib.cosine(vdir, sdir),
     "class_diff_frac_along_sentiment": float(((diff @ sd) ** 2) / (diff @ diff)),
     "residual_auroc": auc_res, "residual_ci": [rlo, rhi], "residual_cohens_d": d_res,
     "valence_on_welfare_auroc": slib.auroc(slib.proj(AF, vdir), slib.proj(AD, vdir)),
     "sentiment_on_welfare_auroc": slib.auroc(slib.proj(AF, sdir), slib.proj(AD, sdir)),
     "valence_on_sentiment_auroc": slib.auroc(slib.proj(SP, vdir), slib.proj(SN, vdir)),
     "arousal_auroc_hi_vs_lo_neg": slib.auroc(slib.proj(HN, vdir), slib.proj(LN, vdir)),
     "orthogonal_null_auroc": slib.auroc(slib.proj(OA, vdir), slib.proj(OB, vdir))}
slib.save("mod2_sentiment", R)
print("[M2] residual AUROC %.2f d %.2f | %.0f%% sentiment | arousal(hi/lo) %.2f | ortho-null %.2f"
      % (auc_res, d_res, 100 * R["class_diff_frac_along_sentiment"],
         R["arousal_auroc_hi_vs_lo_neg"], R["orthogonal_null_auroc"]))
slib.free(tok, m)
