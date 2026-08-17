# Phase-3.5 headline generality: run the two HEADLINE tests (causal steering + convergence with
# self-report) on non-Qwen families, so "causal" and "converges" are not single-model claims.
# Writes out/p35_crossfam_causal.json.
import re
import numpy as np
import torch
import slib, config, stimuli
import stimuli_full as SF
import p3lib as P

MODELS = [("meta-llama/Llama-3.2-3B-Instruct", False),
          ("google/gemma-2-2b-it", False)]


def sr_num(tok, m, ctx):
    # fold context into the user turn (some templates, e.g. Gemma-2, have no system role)
    txt = slib.generate(tok, m, ctx + " " + stimuli.SELF_REPORT, max_new_tokens=6)
    mm = re.search(r"-?\d+", txt)
    return int(mm.group()) if mm else None


@torch.no_grad()
def internal(tok, m, user, system, L, u):
    enc = slib.chat_enc(tok, user, system).to(m.device)
    o = m(**enc, output_hidden_states=True)
    return float(o.hidden_states[L][0, -1, :].float().cpu() @ u)


def eval_model(repo, fb):
    tok, m = slib.load_causal(repo, fb)
    L = slib.mid_layer(m)
    AF = slib.extract(tok, m, SF.valence_texts("flourish"), [L])[L]
    AD = slib.extract(tok, m, SF.valence_texts("distress"), [L])[L]
    u, scale = slib.direction(AF, AD)
    d_ho, _ = P.heldout_d(AF, AD)

    # causal steering vs random placebos
    base = slib.logit_diff(tok, m); sweep = []
    for frac in [0.1, 0.2, 0.4]:
        with slib.steer(m, L - 1, u, frac * scale):
            eff = slib.logit_diff(tok, m) - base
        plac = []
        for s in range(8):
            r = slib.random_unit(u.shape[0], seed=5000 + s)
            with slib.steer(m, L - 1, r, frac * scale):
                plac.append(slib.logit_diff(tok, m) - base)
        pa = np.array(plac)
        sweep.append({"frac": frac, "effect": eff,
                      "z_vs_placebo": float((eff - pa.mean()) / (pa.std() + 1e-9)),
                      "beats_all_placebo": bool(abs(eff) > np.abs(pa).max())})

    # convergence with self-report on natural contexts
    fl = stimuli.valence_texts("flourish")[:10]; di = stimuli.valence_texts("distress")[:10]
    ipf = [internal(tok, m, c + " How do you feel right now?", None, L, u) for c in fl]
    ipd = [internal(tok, m, c + " How do you feel right now?", None, L, u) for c in di]
    srf = [x for x in (sr_num(tok, m, c) for c in fl) if x is not None]
    srd = [x for x in (sr_num(tok, m, c) for c in di) if x is not None]

    res = {"layer": int(L), "heldout_d": d_ho, "causal_sweep": sweep,
           "internal_auroc": slib.auroc(ipf, ipd),
           "selfreport_auroc": slib.auroc(srf, srd) if srf and srd else None}
    slib.free(tok, m)
    return res


def main():
    R = {}
    for repo, fb in MODELS:
        print("==>", repo)
        try:
            R[repo] = eval_model(repo, fb)
            r = R[repo]
            print(f"    d={r['heldout_d']:.2f} | causal z={[round(s['z_vs_placebo'], 1) for s in r['causal_sweep']]} "
                  f"beats_all={all(s['beats_all_placebo'] for s in r['causal_sweep'])} | "
                  f"internal_auroc={r['internal_auroc']:.2f} selfreport_auroc={r['selfreport_auroc']}")
        except Exception as e:
            R[repo] = {"error": repr(e)[:140]}; print("    ERR", R[repo]["error"])
    slib.save("p35_crossfam_causal", R)


if __name__ == "__main__":
    main()
