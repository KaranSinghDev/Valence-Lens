# Phase-3.5 external validity (thorough): does the probe (built from OUR authored stimuli) separate
# INDEPENDENT, human-labeled datasets we did not write? Two different-domain datasets (Twitter +
# Reddit), full stats, plus the sentiment-residual test ON the external data. All datasets already
# cached -- no download needed. Writes out/p35_external.json.
import os, json, random
import numpy as np
import slib, config
import p3lib as P

KEY = "qwen7b_inst"
N_PER = 150

# dair-ai/emotion: 0 sadness,1 joy,2 love,3 anger,4 fear,5 surprise
EMO_POS, EMO_NEG = {1, 2}, {0, 3, 4}
# go_emotions (simplified, 28 labels)
GE_POS = {0, 1, 4, 5, 8, 13, 15, 17, 18, 20, 21, 23}   # admiration..relief (positive)
GE_NEG = {2, 3, 9, 10, 11, 12, 14, 16, 19, 24, 25}     # anger..sadness (negative)


def load_emotion():
    from datasets import load_dataset
    ds = load_dataset("dair-ai/emotion", split="validation")
    pos = [r["text"] for r in ds if r["label"] in EMO_POS]
    neg = [r["text"] for r in ds if r["label"] in EMO_NEG]
    return pos, neg


def load_go():
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="validation")
    pos = [r["text"] for r in ds if len(r["labels"]) == 1 and r["labels"][0] in GE_POS]
    neg = [r["text"] for r in ds if len(r["labels"]) == 1 and r["labels"][0] in GE_NEG]
    return pos, neg


def eval_on(name, pos, neg, tok, m, L, u, u_sent):
    random.seed(0); random.shuffle(pos); random.shuffle(neg)
    pos, neg = pos[:N_PER], neg[:N_PER]
    AP = slib.extract(tok, m, pos, [L])[L]
    AN = slib.extract(tok, m, neg, [L])[L]
    pp, pn = slib.proj(AP, u), slib.proj(AN, u)
    auroc, lo, hi = slib.bootstrap_auroc_ci(pp, pn)
    u_ext, _ = slib.direction(AP, AN)
    # does the probe still separate external labels after removing sentiment?
    APr, ANr = P.project_out(AP, u_sent), P.project_out(AN, u_sent)
    d_res = slib.cohens_d(slib.proj(APr, u), slib.proj(ANr, u))
    # sentiment classifier baseline on the same texts
    sp = [slib.sentiment(t) for t in pos]; sn = [slib.sentiment(t) for t in neg]
    return {
        "n_per_class": len(pos),
        "our_probe_auroc": auroc, "our_probe_auroc_ci95": [lo, hi],
        "our_probe_cohens_d": slib.cohens_d(pp, pn),
        "cos_our_dir_vs_external_dir": slib.cosine(u, u_ext),
        "residual_d_after_removing_sentiment": d_res,
        "sentiment_classifier_auroc": slib.auroc(sp, sn),
    }


def main():
    L = int(json.load(open(os.path.join(config.OUT, "p3_03_confirm.json")))["read_layer"])
    a = P.load_acts(KEY)
    u, _ = slib.direction(a["fl_2"][L], a["di_2"][L])
    u_sent, _ = slib.direction(a["sent_pos"][L], a["sent_neg"][L])

    repo, fb = config.MODELS[KEY]
    tok, m = slib.load_causal(repo, fb)
    R = {"read_layer": L}
    for name, loader in [("emotion_twitter", load_emotion), ("go_emotions_reddit", load_go)]:
        try:
            pos, neg = loader()
            R[name] = eval_on(name, pos, neg, tok, m, L, u, u_sent)
            r = R[name]
            print(f"[{name}] AUROC={r['our_probe_auroc']:.3f} CI{[round(x,3) for x in r['our_probe_auroc_ci95']]} "
                  f"d={r['our_probe_cohens_d']:.2f} | cos(ours,ext)={r['cos_our_dir_vs_external_dir']:.2f} "
                  f"| resid_d(no-sentiment)={r['residual_d_after_removing_sentiment']:.2f} "
                  f"| sentiment-clf AUROC={r['sentiment_classifier_auroc']:.3f}")
        except Exception as e:
            R[name] = {"error": repr(e)[:150]}; print(f"[{name}] ERR", R[name]["error"])
    slib.save("p35_external", R)
    slib.free(tok, m)


if __name__ == "__main__":
    main()
