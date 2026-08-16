import numpy as np
import torch
import slib, config
import stimuli as S


def acts(tag):
    repo, fb = config.MODELS[tag]
    tok, m = slib.load_causal(repo, fb)
    L = slib.mid_layer(m)
    AF = slib.extract(tok, m, S.valence_texts("flourish"), [L])[L]
    AD = slib.extract(tok, m, S.valence_texts("distress"), [L])[L]
    d = m.config.hidden_size
    slib.free(tok, m)
    return AF, AD, d


A_f, A_d, dA = acts("qwen7b_inst")
uA, _ = slib.direction(A_f, A_d)
n = A_f.shape[0]
rng = np.random.default_rng(0); idx = rng.permutation(n); tr, te = idx[:n // 2], idx[n // 2:]

R = {}
for tag in ["qwen1.5b_inst", "smol1.7b"]:
    B_f, B_d, dB = acts(tag)
    # fit alignment B-space -> A-space on TRAIN scenarios, apply A's direction on HELD-OUT
    X = torch.cat([B_f[tr], B_d[tr]]); Y = torch.cat([A_f[tr], A_d[tr]])
    W = slib.ridge_map(X, Y, lam=50.0)
    auc_t = slib.auroc(slib.proj(B_f[te] @ W, uA), slib.proj(B_d[te] @ W, uA))
    # native upper bound: direction re-derived in B, held-out
    uB, _ = slib.direction(B_f[tr], B_d[tr])
    auc_n = slib.auroc(slib.proj(B_f[te], uB), slib.proj(B_d[te], uB))
    R[tag] = {"transfer_auroc_heldout": auc_t, "native_auroc_heldout": auc_n,
              "dimA": dA, "dimB": dB}

slib.save("exp_transfer", R)
print("[transfer] %s" % {k: (round(v["transfer_auroc_heldout"], 2), round(v["native_auroc_heldout"], 2))
                         for k, v in R.items()})
