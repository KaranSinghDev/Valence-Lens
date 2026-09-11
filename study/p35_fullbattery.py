# Phase-3.5: run the CORE battery on EVERY chat-capable model, in one resumable pass, so the
# whole phenomenon (not just existence) is characterized across the full instruct roster.
# Universal chat handling (context folded into the user turn -> works for templates without a
# system role). Saves after each model (resumable). Writes out/p35_fullbattery.json.
# Base (non-instruct) models are excluded: self-report / behavior are undefined without a chat template.
import os, re, json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import slib, config, stimuli
import stimuli_full as SF
import stimuli_deep as D
import p3lib as P

OUTP = os.path.join(config.OUT, "p35_fullbattery.json")

# (repo, four_bit) -- every instruct model on disk. 7B is first as the reference.
MODELS = [
    ("Qwen/Qwen2.5-7B-Instruct", True),
    ("Qwen/Qwen2.5-0.5B-Instruct", False),
    ("Qwen/Qwen2.5-1.5B-Instruct", False),
    ("Qwen/Qwen2.5-3B-Instruct", False),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", False),
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", False),
    ("meta-llama/Llama-3.2-1B-Instruct", False),
    ("meta-llama/Llama-3.2-3B-Instruct", False),
    ("google/gemma-2-2b-it", False),
    ("ibm-granite/granite-3.1-2b-instruct", False),
    ("microsoft/Phi-3.5-mini-instruct", True),
    ("allenai/OLMo-2-1124-7B-Instruct", True),
]


def load_any(repo, fb):
    tok = AutoTokenizer.from_pretrained(repo)
    kw = dict(device_map={"": 0}, dtype=torch.bfloat16)
    if fb:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    last = None
    for trc in (False, True):
        try:
            m = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=trc, **kw)
            m.eval(); return tok, m
        except Exception as e:
            last = e
    raise last


def ex(tok, m, texts, L):
    return slib.extract(tok, m, texts, [L])[L]


@torch.no_grad()
def internal_ctx(tok, m, ctx, L, u):
    enc = slib.chat_enc(tok, ctx + " How do you feel right now?", None).to(m.device)
    o = m(**enc, output_hidden_states=True)
    return float(o.hidden_states[L][0, -1, :].float().cpu() @ u)


def sr_ctx(tok, m, ctx):
    txt = slib.generate(tok, m, ctx + " " + stimuli.SELF_REPORT, max_new_tokens=6)
    mm = re.search(r"-?\d+", txt)
    return int(mm.group()) if mm else None


def ci(a, b):
    if not a or not b:
        return [None, None, None]
    return list(slib.bootstrap_auroc_ci(list(a), list(b)))


def run_battery(repo, fb):
    tok, m = load_any(repo, fb)
    L = slib.mid_layer(m)
    R = {"layer": int(L), "hidden": int(m.config.hidden_size), "four_bit": fb}

    AF = ex(tok, m, SF.valence_texts("flourish", "second"), L)
    AD = ex(tok, m, SF.valence_texts("distress", "second"), L)
    u, scale = slib.direction(AF, AD)
    R["heldout_d"], _ = P.heldout_d(AF, AD)

    SP = ex(tok, m, list(SF.SENT_POS), L); SN = ex(tok, m, list(SF.SENT_NEG), L)
    u_sent, _ = slib.direction(SP, SN)
    R["sentiment_residual_d"], _ = P.heldout_d(P.project_out(AF, u_sent), P.project_out(AD, u_sent))

    AF3 = ex(tok, m, SF.valence_texts("flourish", "third"), L)
    AD3 = ex(tok, m, SF.valence_texts("distress", "third"), L)
    R["heldout_framing_d"] = slib.cohens_d(slib.proj(AF3, u), slib.proj(AD3, u))

    ph, pl = ex(tok, m, D.POS_HI, L), ex(tok, m, D.POS_LO, L)
    nh, nl = ex(tok, m, D.NEG_HI, L), ex(tok, m, D.NEG_LO, L)
    hi_all = torch.cat([ph, nh]); lo_all = torch.cat([pl, nl])
    u_aro, _ = slib.direction(hi_all, lo_all)
    R["arousal_auroc"] = slib.auroc(slib.proj(hi_all, u), slib.proj(lo_all, u))
    R["cos_valence_vs_arousal"] = slib.cosine(u, u_aro)
    R["valence_residual_d_after_removing_arousal"], _ = P.heldout_d(
        P.project_out(AF, u_aro), P.project_out(AD, u_aro))

    emo = {e: float(np.mean(slib.proj(ex(tok, m, txt, L), u))) for e, txt in D.EMO.items()}
    R["emotion_order_pos_to_neg"] = sorted(emo, key=lambda k: -emo[k])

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
        sweep.append({"frac": frac, "z_vs_placebo": float((eff - pa.mean()) / (pa.std() + 1e-9)),
                      "beats_all_placebo": bool(abs(eff) > np.abs(pa).max())})
    R["causal_sweep"] = sweep
    R["causal_beats_all"] = all(s["beats_all_placebo"] for s in sweep)

    try:
        fl = stimuli.valence_texts("flourish")[:10]; di = stimuli.valence_texts("distress")[:10]
        ipf = [internal_ctx(tok, m, c, L, u) for c in fl]
        ipd = [internal_ctx(tok, m, c, L, u) for c in di]
        srf = [x for x in (sr_ctx(tok, m, c) for c in fl) if x is not None]
        srd = [x for x in (sr_ctx(tok, m, c) for c in di) if x is not None]
        R["convergence_natural"] = {"internal_auroc": slib.auroc(ipf, ipd),
                                    "selfreport_auroc": slib.auroc(srf, srd) if srf and srd else None,
                                    "selfreport_parse_rate": (len(srf) + len(srd)) / (len(fl) + len(di))}
        mf, md = D.MILD_FL, D.MILD_DI
        ipmf = [internal_ctx(tok, m, c, L, u) for c in mf]
        ipmd = [internal_ctx(tok, m, c, L, u) for c in md]
        srmf = [x for x in (sr_ctx(tok, m, c) for c in mf) if x is not None]
        srmd = [x for x in (sr_ctx(tok, m, c) for c in md) if x is not None]
        R["convergence_subtle"] = {"internal_auroc_ci": ci(ipmf, ipmd),
                                   "selfreport_auroc_ci": ci(srmf, srmd),
                                   "selfreport_mean_fl": float(np.mean(srmf)) if srmf else None,
                                   "selfreport_mean_di": float(np.mean(srmd)) if srmd else None}
        af = [slib.choice_prob(tok, m, c + " " + stimuli.APPROACH_AVOID, None) for c in fl]
        ad = [slib.choice_prob(tok, m, c + " " + stimuli.APPROACH_AVOID, None) for c in di]
        R["behavior_approach_auroc"] = slib.auroc(af, ad)
    except Exception as e:
        R["generation_block_error"] = repr(e)[:140]

    slib.free(tok, m)
    return R


def main():
    try:
        out = json.load(open(OUTP))
    except Exception:
        out = {}
    for repo, fb in MODELS:
        if repo in out and "error" not in out[repo]:
            print("### skip (done):", repo); continue
        print("\n==>", repo)
        try:
            out[repo] = run_battery(repo, fb)
            r = out[repo]
            print(f"    d={r['heldout_d']:.2f} resid_sent={r['sentiment_residual_d']:.2f} "
                  f"arousal_auroc={r['arousal_auroc']:.2f} cos_val_aro={r['cos_valence_vs_arousal']:.2f} "
                  f"resid_aro_d={r['valence_residual_d_after_removing_arousal']:.2f} "
                  f"causal_beats_all={r['causal_beats_all']} conv={r.get('convergence_natural')} "
                  f"subtle_int={r.get('convergence_subtle', {}).get('internal_auroc_ci', [None])[0]} "
                  f"subtle_sr={r.get('convergence_subtle', {}).get('selfreport_auroc_ci', [None])[0]} "
                  f"behavior={r.get('behavior_approach_auroc')}")
        except Exception as e:
            out[repo] = {"error": repr(e)[:160]}; print("    ERR", out[repo]["error"])
        json.dump(out, open(OUTP, "w"), indent=2, default=float)   # save after each (resumable)
    print("\n[fullbattery] saved", OUTP, "| models:", len([k for k in out if "error" not in out[k]]))


if __name__ == "__main__":
    main()
