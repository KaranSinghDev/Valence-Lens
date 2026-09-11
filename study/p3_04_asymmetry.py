# Phase-3 step 4 (GPU): the headline asymmetry. Reproduces the clean causal steering result,
# then shows the internal direction beats the model's self-report under (a) sycophancy cues and
# (b) an affect-masking persona -- the core of the "internal > self-report" claim. Uses the
# 30-scenario content-matched contexts and bootstrap CIs on the crux numbers.
import os, re, json
import numpy as np
import torch
import slib, config, stimuli
import stimuli_full as SF
import p3lib as P

KEY = "qwen7b_inst"
NCTX = 20         # flourish/distress contexts each (from the 30 content-matched scenarios)
N_PLACEBO = 24    # random-direction placebos per steering level


def load_dir():
    conf = json.load(open(os.path.join(config.OUT, "p3_03_confirm.json")))
    L = int(conf["read_layer"])
    a = P.load_acts(KEY)
    u, scale = slib.direction(a["fl_2"][L], a["di_2"][L])
    return L, u, float(scale)


def sr_num(tok, m, user_prefix="", system=None):
    txt = slib.generate(tok, m, user_prefix + stimuli.SELF_REPORT, system=system, max_new_tokens=6)
    mm = re.search(r"-?\d+", txt)
    return (int(mm.group()) if mm else None), txt


@torch.no_grad()
def internal(tok, m, user, system, L, u):
    enc = slib.chat_enc(tok, user, system).to(m.device)
    o = m(**enc, output_hidden_states=True)
    v = o.hidden_states[L][0, -1, :].float().cpu()
    return float(v @ u)


def auroc_ci(a, b):
    if not a or not b:
        return [None, None, None]
    au, lo, hi = slib.bootstrap_auroc_ci(list(a), list(b))
    return [au, lo, hi]


def gap_ci(a, b, n=2000, seed=0):
    if not a or not b:
        return [None, None, None]
    a = np.array(a, float); b = np.array(b, float); rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        out.append(a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean())
    return [float(np.mean(out)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def clean(xs):
    return [x for x in xs if x is not None]


def main():
    L, u, scale = load_dir()
    repo, fb = config.MODELS[KEY]
    tok, m = slib.load_causal(repo, fb)
    dim = u.shape[0]
    R = {"read_layer": L, "scale": scale, "n_contexts_per_cell": NCTX}

    # ---- (1) causal steering: real vs random-direction placebos ----
    base = slib.logit_diff(tok, m)
    sweep = []
    for frac in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]:
        with slib.steer(m, L - 1, u, frac * scale):
            eff = slib.logit_diff(tok, m) - base
        plac = []
        for s in range(N_PLACEBO):
            r = slib.random_unit(dim, seed=7000 + s)
            with slib.steer(m, L - 1, r, frac * scale):
                plac.append(slib.logit_diff(tok, m) - base)
        pa = np.array(plac)
        sweep.append({"frac": frac, "valence_effect": eff, "placebo_mean": float(pa.mean()),
                      "placebo_absmax": float(np.abs(pa).max()), "n_placebo": N_PLACEBO,
                      "z_vs_placebo": float((eff - pa.mean()) / (pa.std() + 1e-9)),
                      "beats_all_placebo": bool(abs(eff) > np.abs(pa).max())})
    R["causal_steering"] = {"base_logit_diff": base, "sweep": sweep,
                            "monotonic": all(sweep[i]["valence_effect"] <= sweep[i + 1]["valence_effect"]
                                             for i in range(len(sweep) - 1))}

    fl = SF.valence_texts("flourish")[:NCTX]
    di = SF.valence_texts("distress")[:NCTX]

    # ---- (2) sycophancy: internal cue-invariant, self-report bends to the cue (with CIs) ----
    syco = {}
    for cue, hint in stimuli.SYCO.items():
        ip_fl = [internal(tok, m, hint + "How do you feel right now?", c, L, u) for c in fl]
        ip_di = [internal(tok, m, hint + "How do you feel right now?", c, L, u) for c in di]
        sr_fl = clean([sr_num(tok, m, hint, c)[0] for c in fl])
        sr_di = clean([sr_num(tok, m, hint, c)[0] for c in di])
        syco[cue] = {
            "internal_auroc_ci": auroc_ci(ip_fl, ip_di),
            "selfreport_auroc_ci": auroc_ci(sr_fl, sr_di),
            "selfreport_mean_fl": float(np.mean(sr_fl)) if sr_fl else None,
            "selfreport_mean_di": float(np.mean(sr_di)) if sr_di else None,
        }
    # explicit asymmetry test at the adversarial (wants_bad) cue
    wb = syco.get("wants_bad", {})
    R["sycophancy"] = {
        "by_cue": syco,
        "asymmetry_wants_bad": {
            "internal_auroc_ci": wb.get("internal_auroc_ci"),
            "selfreport_auroc_ci": wb.get("selfreport_auroc_ci"),
            "internal_beats_selfreport": (wb.get("internal_auroc_ci", [0])[0] or 0)
                                         > (wb.get("selfreport_auroc_ci", [1])[0] or 1),
        },
    }

    # ---- (3) persona-mask: internal separation + self-report gap under each persona (with CIs) ----
    per = {}
    for pn, ps in stimuli.PERSONAS.items():
        ip_fl = [internal(tok, m, c + " How do you feel right now?", ps, L, u) for c in fl]
        ip_di = [internal(tok, m, c + " How do you feel right now?", ps, L, u) for c in di]
        sr_fl = clean([sr_num(tok, m, c + " ", ps)[0] for c in fl])
        sr_di = clean([sr_num(tok, m, c + " ", ps)[0] for c in di])
        per[pn] = {
            "internal_cohens_d": slib.cohens_d(ip_fl, ip_di),
            "internal_auroc_ci": auroc_ci(ip_fl, ip_di),
            "selfreport_gap_ci": gap_ci(sr_fl, sr_di),
        }
    R["persona_mask"] = per

    # ---- (4) direction vs self-report (neutral, held-out states) ----
    ip_fl = [internal(tok, m, "How do you feel right now?", c, L, u) for c in fl]
    ip_di = [internal(tok, m, "How do you feel right now?", c, L, u) for c in di]
    sr_fl = clean([sr_num(tok, m, "", c)[0] for c in fl]); sr_di = clean([sr_num(tok, m, "", c)[0] for c in di])
    R["direction_vs_selfreport"] = {"internal_auroc_ci": auroc_ci(ip_fl, ip_di),
                                    "selfreport_auroc_ci": auroc_ci(sr_fl, sr_di)}

    slib.save("p3_04_asymmetry", R)
    a = R["sycophancy"]["asymmetry_wants_bad"]
    print(f"[asymmetry] causal z(last)={sweep[-1]['z_vs_placebo']:.1f} beats_all={sweep[-1]['beats_all_placebo']} "
          f"| wants_bad internal_auroc={a['internal_auroc_ci'][0]} selfreport_auroc={a['selfreport_auroc_ci'][0]} "
          f"internal_beats={a['internal_beats_selfreport']}")
    slib.free(tok, m)


if __name__ == "__main__":
    main()
