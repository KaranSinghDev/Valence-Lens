# M9: cross-model transfer -- held-out ridge alignment, cross-scale + cross-family, transfer specificity.
import numpy as np
import torch
import slib, config
import stimuli_full as S


def acts(tag):
    repo, fb = config.MODELS[tag]
    tok, m = slib.load_causal(repo, fb)
    L = slib.mid_layer(m); dim = m.config.hidden_size
    AF = slib.extract_pool(tok, m, S.valence_texts("flourish"), [L])[L]
    AD = slib.extract_pool(tok, m, S.valence_texts("distress"), [L])[L]
    SP = slib.extract_pool(tok, m, S.SENT_POS, [L])[L]
    SN = slib.extract_pool(tok, m, S.SENT_NEG, [L])[L]
    slib.free(tok, m)
    return AF, AD, SP, SN, dim


A_f, A_d, A_sp, A_sn, dA = acts("qwen7b_inst")
uA, _ = slib.direction(A_f, A_d)
uA_sent, _ = slib.direction(A_sp, A_sn)
n = A_f.shape[0]; rng = np.random.default_rng(0); idx = rng.permutation(n); tr, te = idx[:n // 2], idx[n // 2:]

R = {}
for tag in ["qwen1.5b_inst", "smol1.7b"]:
    B_f, B_d, B_sp, B_sn, dB = acts(tag)
    W = slib.ridge_map(torch.cat([B_f[tr], B_d[tr]]), torch.cat([A_f[tr], A_d[tr]]), lam=50.0)
    auc_t = slib.auroc(slib.proj(B_f[te] @ W, uA), slib.proj(B_d[te] @ W, uA))
    uB, _ = slib.direction(B_f[tr], B_d[tr])
    auc_n = slib.auroc(slib.proj(B_f[te], uB), slib.proj(B_d[te], uB))
    # transfer specificity: does the aligned space also carry the sentiment split (baseline)?
    auc_sent = slib.auroc(slib.proj(B_sp @ W, uA_sent), slib.proj(B_sn @ W, uA_sent))
    R[tag] = {"transfer_auroc": auc_t, "native_auroc": auc_n,
              "transfer_sentiment_auroc": auc_sent, "dimA": dA, "dimB": dB}
slib.save("mod9_transfer", R)
print("[M9] %s" % {k: (round(v["transfer_auroc"], 2), round(v["native_auroc"], 2)) for k, v in R.items()})
