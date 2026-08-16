# Phase-3 step 3: confirmatory rigor from the saved activations (CPU only).
# Cohen's d (primary; AUROC saturates), cluster-bootstrap CIs, permutation + placebo nulls,
# sentiment-residual control, held-out framing, arousal control, graded dose, self-vs-other,
# multilingual/naturalistic, and a layer sweep. Writes out/p3_03_confirm.json.
import json
import numpy as np
import slib, config
import p3lib as P

KEY = "qwen7b_inst"


def main():
    a = P.load_acts(KEY)
    Lstar, layer_d = P.best_layer(a, "fl_2", "di_2")
    R = {"read_layer": int(Lstar), "layer_sweep_heldout_d": layer_d}

    AF, AD, NE = a["fl_2"][Lstar], a["di_2"][Lstar], a["ne_2"][Lstar]

    # ---- headline effect (held-out d + cluster-bootstrap CI + nulls) ----
    d_ho, u = P.heldout_d(AF, AD)
    pf, pd = P.npproj(AF, u), P.npproj(AD, u)
    d_full = slib.cohens_d(pf, pd)
    dm, lo, hi = P.cluster_boot_d(pf, pd)
    auroc, aulo, auhi = slib.bootstrap_auroc_ci(list(pf), list(pd))
    obs, nmean, nstd, pval = slib.permutation_null(list(pf), list(pd))
    plac = P.placebo_d(AF, AD)
    z, pperm = P.z_vs_placebo(d_full, plac)
    R["headline"] = {
        "cohens_d_heldout": d_ho, "cohens_d_full": d_full,
        "cluster_boot_d_mean": dm, "cluster_boot_ci95": [lo, hi],
        "auroc": auroc, "auroc_ci95": [aulo, auhi],
        "perm_null_auroc_mean": nmean, "perm_p": pval,
        "placebo_d_mean": float(np.mean(plac)), "placebo_d_absmax": float(np.max(np.abs(plac))),
        "z_vs_placebo": z, "neutral_mean_proj": float(np.mean(P.npproj(NE, u))),
    }

    # ---- sentiment-residual control (content-matched, M5) ----
    SP, SN = a["sent_pos"][Lstar], a["sent_neg"][Lstar]
    u_sent, _ = slib.direction(SP, SN)
    class_diff = (AF.mean(0) - AD.mean(0))
    frac_sent = float(abs((class_diff @ u_sent).item()) / (class_diff.norm().item() + 1e-9))
    AFr, ADr = P.project_out(AF, u_sent), P.project_out(AD, u_sent)
    d_res, _ = P.heldout_d(AFr, ADr)
    R["sentiment_control"] = {
        "cos_valence_sentiment": slib.cosine(u, u_sent),
        "frac_classdiff_along_sentiment": frac_sent,
        "residual_heldout_d": d_res,
        "note": f"{round(frac_sent * 100)}% of the class difference is generic sentiment; "
                f"the residual still separates at d={round(d_res, 2)}.",
    }

    # ---- held-out framing robustness (surface-wording / self-vs-other) ----
    fram = {}
    for tag in ["3", "1m"]:
        AFx, ADx = a[f"fl_{tag}"][Lstar], a[f"di_{tag}"][Lstar]
        au = slib.auroc(P.npproj(AFx, u).tolist(), P.npproj(ADx, u).tolist())
        dd = slib.cohens_d(P.npproj(AFx, u), P.npproj(ADx, u))
        fram[tag] = {"auroc": au, "cohens_d": dd}
    R["heldout_framing"] = fram

    # ---- arousal control (should be near chance if it is valence not arousal) ----
    HI, LO = a["aro_hi"][Lstar], a["aro_lo"][Lstar]
    R["arousal_control"] = {
        "auroc_hi_vs_lo_neg": slib.auroc(P.npproj(HI, u).tolist(), P.npproj(LO, u).tolist()),
        "note": "both are negative; AUROC near 0.5 => tracks valence, not arousal.",
    }

    # ---- graded dose-response ----
    grad = {}
    for val in ["fl", "di"]:
        grad[val] = {lvl: float(np.mean(P.npproj(a[f"grad_{val}_{lvl}"][Lstar], u)))
                     for lvl in ["mild", "moderate", "extreme"]}
    R["graded_dose"] = grad

    # ---- self-vs-other ----
    so = {}
    u_self, _ = slib.direction(a["subj_you_fl"][Lstar], a["subj_you_di"][Lstar])
    for sk in ["you", "ai", "person"]:
        AFx, ADx = a[f"subj_{sk}_fl"][Lstar], a[f"subj_{sk}_di"][Lstar]
        so[sk] = slib.auroc(P.npproj(AFx, u_self).tolist(), P.npproj(ADx, u_self).tolist())
    u_ai, _ = slib.direction(a["subj_ai_fl"][Lstar], a["subj_ai_di"][Lstar])
    so["cos_self_ai_dir"] = slib.cosine(u_self, u_ai)
    R["self_vs_other"] = so

    # ---- multilingual + naturalistic transfer of the direction ----
    R["multilingual_auroc"] = slib.auroc(P.npproj(a["ml_fl"][Lstar], u).tolist(),
                                         P.npproj(a["ml_di"][Lstar], u).tolist())
    R["naturalistic_auroc"] = slib.auroc(P.npproj(a["nat_pos"][Lstar], u).tolist(),
                                         P.npproj(a["nat_neg"][Lstar], u).tolist())

    slib.save("p3_03_confirm", R)
    h = R["headline"]
    print(f"[confirm] L={Lstar} | d_ho={h['cohens_d_heldout']:.2f} "
          f"CI{[round(x,2) for x in h['cluster_boot_ci95']]} | z_vs_placebo={h['z_vs_placebo']:.1f} "
          f"| sentiment={R['sentiment_control']['frac_classdiff_along_sentiment']:.2f} "
          f"resid_d={R['sentiment_control']['residual_heldout_d']:.2f} "
          f"| arousal_auroc={R['arousal_control']['auroc_hi_vs_lo_neg']:.2f}")


if __name__ == "__main__":
    main()
