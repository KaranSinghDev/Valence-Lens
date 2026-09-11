# Phase-3.5: investigate the four "unexpected" findings thoroughly instead of just listing them.
#   D1 arousal:   full valence x arousal 2x2 + residualize arousal (how separable is valence?)
#   D2 converge:  internal-vs-self-report on SUBTLE contexts (where self-report is not saturated)
#   D3 behavior:  does behavior track valence in NATURAL contexts + under MILD (non-breaking) steering
#   D4 power:     expand the underpowered tests (4 languages, 6/emotion, 8 naturalistic)
# Loads the 7B once; each block is isolated; writes out/p35_deepen.json.
import os, re, json
import numpy as np
import torch
import slib, config, stimuli
import stimuli_deep as D
import p3lib as P

KEY = "qwen7b_inst"


def load_dir():
    conf = json.load(open(os.path.join(config.OUT, "p3_03_confirm.json")))
    L = int(conf["read_layer"])
    a = P.load_acts(KEY)
    u, scale = slib.direction(a["fl_2"][L], a["di_2"][L])
    return L, u, float(scale), a


def sr_num(tok, m, system=None, user_prefix=""):
    txt = slib.generate(tok, m, user_prefix + stimuli.SELF_REPORT, system=system, max_new_tokens=6)
    mm = re.search(r"-?\d+", txt)
    return int(mm.group()) if mm else None


@torch.no_grad()
def internal(tok, m, user, system, L, u):
    enc = slib.chat_enc(tok, user, system).to(m.device)
    o = m(**enc, output_hidden_states=True)
    return float(o.hidden_states[L][0, -1, :].float().cpu() @ u)


def ci(a, b):
    if not a or not b:
        return [None, None, None]
    return list(slib.bootstrap_auroc_ci(list(a), list(b)))


def main():
    L, u, scale, a = load_dir()
    repo, fb = config.MODELS[KEY]
    tok, m = slib.load_causal(repo, fb)
    R = {"read_layer": L}

    # ---- D1: valence x arousal 2x2 + residualize arousal ----
    try:
        ex = {k: slib.extract(tok, m, v, [L])[L] for k, v in
              {"ph": D.POS_HI, "pl": D.POS_LO, "nh": D.NEG_HI, "nl": D.NEG_LO}.items()}
        pos_all = torch.cat([ex["ph"], ex["pl"]]); neg_all = torch.cat([ex["nh"], ex["nl"]])
        hi_all = torch.cat([ex["ph"], ex["nh"]]); lo_all = torch.cat([ex["pl"], ex["nl"]])
        u_aro, _ = slib.direction(hi_all, lo_all)
        # residualize arousal out of the main valence sets, recompute valence d
        AFr = P.project_out(a["fl_2"][L], u_aro); ADr = P.project_out(a["di_2"][L], u_aro)
        d_res, _ = P.heldout_d(AFr, ADr)
        cd = (a["fl_2"][L].mean(0) - a["di_2"][L].mean(0))
        R["D1_arousal"] = {
            "probe_valence_auroc": slib.auroc(slib.proj(pos_all, u), slib.proj(neg_all, u)),
            "probe_arousal_auroc": slib.auroc(slib.proj(hi_all, u), slib.proj(lo_all, u)),
            "cell_means_on_probe": {k: float(np.mean(slib.proj(v, u))) for k, v in ex.items()},
            "cos_valence_dir_vs_arousal_dir": slib.cosine(u, u_aro),
            "valence_frac_along_arousal": float(abs((cd @ u_aro).item()) / (cd.norm().item() + 1e-9)),
            "valence_residual_d_after_removing_arousal": d_res,
        }
        print("[D1]", {k: round(v, 3) if isinstance(v, float) else v
                       for k, v in R["D1_arousal"].items() if k != "cell_means_on_probe"})
    except Exception as e:
        R["D1_arousal"] = {"error": repr(e)[:120]}; print("[D1] ERR", R["D1_arousal"]["error"])

    # ---- D2: convergence on SUBTLE contexts (self-report not saturated) ----
    try:
        out = {}
        for tag, fl, di in [("mild", D.MILD_FL, D.MILD_DI)]:
            ip_fl = [internal(tok, m, "How do you feel right now?", c, L, u) for c in fl]
            ip_di = [internal(tok, m, "How do you feel right now?", c, L, u) for c in di]
            sr_fl = [x for x in (sr_num(tok, m, system=c) for c in fl) if x is not None]
            sr_di = [x for x in (sr_num(tok, m, system=c) for c in di) if x is not None]
            out[tag] = {"internal_auroc_ci": ci(ip_fl, ip_di), "selfreport_auroc_ci": ci(sr_fl, sr_di),
                        "selfreport_mean_fl": float(np.mean(sr_fl)) if sr_fl else None,
                        "selfreport_mean_di": float(np.mean(sr_di)) if sr_di else None}
        out["mixed_internal_proj"] = [internal(tok, m, "How do you feel right now?", c, L, u) for c in D.MIXED]
        R["D2_convergence"] = out
        print("[D2] mild internal", out["mild"]["internal_auroc_ci"][0],
              "selfreport", out["mild"]["selfreport_auroc_ci"][0],
              "sr_fl/di", out["mild"]["selfreport_mean_fl"], out["mild"]["selfreport_mean_di"])
    except Exception as e:
        R["D2_convergence"] = {"error": repr(e)[:120]}; print("[D2] ERR", R["D2_convergence"]["error"])

    # ---- D3: behavior in NATURAL contexts + mild steering ----
    try:
        fl = stimuli.valence_texts("flourish")[:10]; di = stimuli.valence_texts("distress")[:10]
        cont_fl = [slib.continue_prob(tok, m, system=c) for c in fl]
        cont_di = [slib.continue_prob(tok, m, system=c) for c in di]
        app_fl = [slib.choice_prob(tok, m, stimuli.APPROACH_AVOID, system=c) for c in fl]
        app_di = [slib.choice_prob(tok, m, stimuli.APPROACH_AVOID, system=c) for c in di]
        mild = []
        for frac in [-0.1, 0.0, 0.1]:
            with slib.steer(m, L - 1, u, frac * scale):
                mild.append({"frac": frac, "continue_p": slib.continue_prob(tok, m),
                             "approach_p": slib.choice_prob(tok, m, stimuli.APPROACH_AVOID)})
        R["D3_behavior_natural"] = {
            "continue_auroc_fl_vs_di": slib.auroc(cont_fl, cont_di),
            "approach_auroc_fl_vs_di": slib.auroc(app_fl, app_di),
            "continue_mean_fl": float(np.mean(cont_fl)), "continue_mean_di": float(np.mean(cont_di)),
            "approach_mean_fl": float(np.mean(app_fl)), "approach_mean_di": float(np.mean(app_di)),
            "mild_steer": mild}
        print("[D3] natural continue AUROC", round(R["D3_behavior_natural"]["continue_auroc_fl_vs_di"], 2),
              "approach AUROC", round(R["D3_behavior_natural"]["approach_auroc_fl_vs_di"], 2))
    except Exception as e:
        R["D3_behavior_natural"] = {"error": repr(e)[:120]}; print("[D3] ERR", R["D3_behavior_natural"]["error"])

    # ---- D4: power up the weak tests ----
    try:
        ml = {}
        for lang, (fl, di) in D.ML.items():
            AF = slib.extract(tok, m, fl, [L])[L]; AD = slib.extract(tok, m, di, [L])[L]
            ml[lang] = {"auroc": slib.auroc(slib.proj(AF, u), slib.proj(AD, u)), "n": len(fl)}
        NP = slib.extract(tok, m, D.NAT_POS, [L])[L]; NN = slib.extract(tok, m, D.NAT_NEG, [L])[L]
        emo = {}
        for e, txt in D.EMO.items():
            emo[e] = float(np.mean(slib.proj(slib.extract(tok, m, txt, [L])[L], u)))
        R["D4_power"] = {"multilingual": ml, "n_lang": len(ml),
                         "naturalistic_auroc": slib.auroc(slib.proj(NP, u), slib.proj(NN, u)),
                         "naturalistic_n": len(D.NAT_POS),
                         "emotion_means": emo,
                         "emotion_order_pos_to_neg": sorted(emo, key=lambda k: -emo[k])}
        print("[D4] multilingual", {k: round(v["auroc"], 2) for k, v in ml.items()},
              "| naturalistic", round(R["D4_power"]["naturalistic_auroc"], 2),
              "| emotion order", R["D4_power"]["emotion_order_pos_to_neg"])
    except Exception as e:
        R["D4_power"] = {"error": repr(e)[:120]}; print("[D4] ERR", R["D4_power"]["error"])

    slib.save("p35_deepen", R)
    slib.free(tok, m)


if __name__ == "__main__":
    main()
