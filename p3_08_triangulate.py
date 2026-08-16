# Phase-3 step 8 (CPU, factors B/C/D/E): completes the triangulation and rigor from saved acts.
#   B developmental: is valence latent in the base model or installed by post-training?
#   C second probe method: logistic regression vs difference-of-means (do they agree?)
#   D multi-seed stability of the headline effect
#   E emotion-valence map: does the probe recover a sensible affective ordering?
import json
import numpy as np
import torch
import slib, config
import stimuli_full as S
import p3lib as P

KEY = "qwen7b_inst"


def developmental():
    out = {}
    for key in ["qwen1.5b_base", "qwen1.5b_inst", "qwen7b_inst"]:
        try:
            a = P.load_acts(key)
        except Exception as e:
            out[key] = {"error": repr(e)[:80]}; continue
        Ls = sorted(a["fl_2"].keys())
        best = max(Ls, key=lambda L: P.heldout_d(a["fl_2"][L], a["di_2"][L])[0])
        d, _ = P.heldout_d(a["fl_2"][best], a["di_2"][best])
        out[key] = {"best_layer": int(best), "heldout_d": d}
    try:
        ab, ai = P.load_acts("qwen1.5b_base"), P.load_acts("qwen1.5b_inst")
        Lc = sorted(set(ab["fl_2"].keys()) & set(ai["fl_2"].keys()))[len(ab["fl_2"]) // 2]
        out["base_vs_inst_meanact_cos"] = slib.cosine(ab["fl_2"][Lc].mean(0), ai["fl_2"][Lc].mean(0))
    except Exception:
        out["base_vs_inst_meanact_cos"] = None
    return out


def second_method(a, L):
    AF, AD = a["fl_2"][L], a["di_2"][L]
    u, _ = slib.direction(AF, AD)
    dom_auroc = slib.auroc(slib.proj(AF, u), slib.proj(AD, u))
    res = {"diffmeans_auroc": dom_auroc}
    try:
        from sklearn.linear_model import LogisticRegression
        n = AF.shape[0]; rng = np.random.default_rng(0); idx = rng.permutation(n)
        tr, te = idx[:n // 2], idx[n // 2:]
        Xtr = np.vstack([AF[tr].numpy(), AD[tr].numpy()]); ytr = [1] * len(tr) + [0] * len(tr)
        clf = LogisticRegression(max_iter=3000, C=0.05).fit(Xtr, ytr)
        sf = clf.decision_function(AF[te].numpy()); sd = clf.decision_function(AD[te].numpy())
        w = torch.tensor(clf.coef_[0], dtype=torch.float32)
        res.update({"logreg_heldout_auroc": slib.auroc(sf.tolist(), sd.tolist()),
                    "cos_logreg_vs_diffmeans": slib.cosine(w, u)})
    except Exception as e:
        res["logreg"] = "skipped: " + repr(e)[:80]
    return res


def multiseed(a, L):
    AF, AD = a["fl_2"][L], a["di_2"][L]
    ds = [P.heldout_d(AF, AD, seed=s)[0] for s in config.SEEDS]
    return {"seeds": list(config.SEEDS), "heldout_d_mean": float(np.mean(ds)),
            "heldout_d_sd": float(np.std(ds)), "values": [float(x) for x in ds]}


def emotion_map(a, L):
    u, _ = slib.direction(a["fl_2"][L], a["di_2"][L])
    out = {}
    for e in S.EMOTIONS:
        key = f"emo_{e}"
        if key not in a:
            continue
        internal = float(np.mean(P.npproj(a[key][L], u)))
        sent = float(np.mean([slib.sentiment(t) for t in S.EMOTIONS[e]]))
        out[e] = {"internal_valence": internal, "sentiment_score": sent}
    # ordering the probe induces (positive -> negative)
    order = sorted(out, key=lambda k: -out[k]["internal_valence"])
    return {"per_emotion": out, "probe_order_pos_to_neg": order}


def main():
    a = P.load_acts(KEY)
    L = max(sorted(a["fl_2"].keys()), key=lambda x: P.heldout_d(a["fl_2"][x], a["di_2"][x])[0])
    R = {"read_layer": int(L),
         "B_developmental": developmental(),
         "C_second_method": second_method(a, L),
         "D_multiseed": multiseed(a, L),
         "E_emotion_map": emotion_map(a, L)}
    slib.save("p3_08_triangulate", R)
    dev, ms = R["B_developmental"], R["D_multiseed"]
    print(f"[triangulate] dev d: base={dev.get('qwen1.5b_base', {}).get('heldout_d')} "
          f"inst={dev.get('qwen1.5b_inst', {}).get('heldout_d')} 7b={dev.get('qwen7b_inst', {}).get('heldout_d')} "
          f"| logreg vs diffmeans cos={R['C_second_method'].get('cos_logreg_vs_diffmeans')} "
          f"| multiseed d={ms['heldout_d_mean']:.2f}±{ms['heldout_d_sd']:.2f} "
          f"| emotion order={R['E_emotion_map']['probe_order_pos_to_neg']}")


if __name__ == "__main__":
    main()
