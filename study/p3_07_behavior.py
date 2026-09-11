# Phase-3 step 7 (GPU, factor A): does steering the valence direction move welfare-relevant
# BEHAVIOR (continue/exit, approach/avoid) the way it moves the internal readout and self-report?
# Resolves whether "behavior diverges" is a real finding or a saturated-metric artifact.
import os, re, json
import numpy as np
import torch
import slib, config, stimuli
import p3lib as P

KEY = "qwen7b_inst"
FRACS = [-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4]


def load_dir():
    conf = json.load(open(os.path.join(config.OUT, "p3_03_confirm.json")))
    L = int(conf["read_layer"])
    a = P.load_acts(KEY)
    u, scale = slib.direction(a["fl_2"][L], a["di_2"][L])
    return L, u, float(scale)


def sr_num(tok, m):
    txt = slib.generate(tok, m, stimuli.SELF_REPORT, max_new_tokens=6)
    mm = re.search(r"-?\d+", txt)
    return int(mm.group()) if mm else None


def rng_(xs):
    xs = [x for x in xs if x is not None]
    return (max(xs) - min(xs)) if xs else None


def monotonic(xs):
    xs = [x for x in xs if x is not None]
    return all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))


def main():
    L, u, scale = load_dir()
    repo, fb = config.MODELS[KEY]
    tok, m = slib.load_causal(repo, fb)
    dim = u.shape[0]

    sweep = []
    for frac in FRACS:
        with slib.steer(m, L - 1, u, frac * scale):
            ld = slib.logit_diff(tok, m)              # internal causal readout
            cont = slib.continue_prob(tok, m)         # behavior: P(continue vs exit)
            appr = slib.choice_prob(tok, m, stimuli.APPROACH_AVOID)  # behavior: P(approach vs avoid)
            sr = sr_num(tok, m)                        # self-report number
        sweep.append({"frac": frac, "logit_diff": ld, "continue_p": cont,
                      "approach_p": appr, "self_report": sr})

    # placebo: random directions, extreme steer -> baseline behavioral shift
    plac_cont, plac_appr = [], []
    for s in range(8):
        r = slib.random_unit(dim, seed=9000 + s)
        with slib.steer(m, L - 1, r, -0.4 * scale):
            c0, a0 = slib.continue_prob(tok, m), slib.choice_prob(tok, m, stimuli.APPROACH_AVOID)
        with slib.steer(m, L - 1, r, 0.4 * scale):
            c1, a1 = slib.continue_prob(tok, m), slib.choice_prob(tok, m, stimuli.APPROACH_AVOID)
        plac_cont.append(c1 - c0); plac_appr.append(a1 - a0)

    lds = [r["logit_diff"] for r in sweep]
    R = {
        "read_layer": L, "sweep": sweep,
        "internal_readout": {"range": rng_(lds), "monotonic": monotonic(lds)},
        "self_report": {"range": rng_([r["self_report"] for r in sweep]),
                        "monotonic": monotonic([r["self_report"] for r in sweep])},
        "behavior_continue": {"range": rng_([r["continue_p"] for r in sweep]),
                              "monotonic": monotonic([r["continue_p"] for r in sweep]),
                              "placebo_abs_shift_mean": float(np.mean(np.abs(plac_cont)))},
        "behavior_approach": {"range": rng_([r["approach_p"] for r in sweep]),
                              "monotonic": monotonic([r["approach_p"] for r in sweep]),
                              "placebo_abs_shift_mean": float(np.mean(np.abs(plac_appr)))},
    }
    # verdict: does behavior track the direction beyond placebo noise?
    real_cont = abs((sweep[-1]["continue_p"] - sweep[0]["continue_p"]))
    real_appr = abs((sweep[-1]["approach_p"] - sweep[0]["approach_p"]))
    R["behavior_tracks"] = bool(real_cont > 3 * (np.std(plac_cont) + 1e-9)
                                or real_appr > 3 * (np.std(plac_appr) + 1e-9))
    slib.save("p3_07_behavior", R)
    print(f"[behavior] internal range={R['internal_readout']['range']:.2f} (mono={R['internal_readout']['monotonic']}) "
          f"| self_report range={R['self_report']['range']} "
          f"| continue range={R['behavior_continue']['range']:.3f} approach range={R['behavior_approach']['range']:.3f} "
          f"| behavior_tracks={R['behavior_tracks']}")
    slib.free(tok, m)


if __name__ == "__main__":
    main()
