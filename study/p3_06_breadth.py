# Phase-3 step 6 (OPTIONAL, GPU): cross-family breadth -- does a separable, sentiment-residual,
# arousal-invariant valence direction exist in NON-Qwen open models too? Supporting evidence
# only ("not a Qwen artifact"), never the headline. Gated by env RUN_BREADTH=1.
import os
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import slib, config
import stimuli_full as S
import p3lib as P

# curated idle-roster models (already cached), varied architecture/org
MODELS = [
    ("meta-llama/Llama-3.2-3B-Instruct", False),
    ("google/gemma-2-2b-it", False),
    ("microsoft/Phi-3.5-mini-instruct", True),
    ("allenai/OLMo-2-1124-7B-Instruct", True),
]


def local_load(repo, fb):
    tok = AutoTokenizer.from_pretrained(repo)
    kw = dict(device_map={"": 0}, dtype=torch.bfloat16)
    if fb:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    for trc in (False, True):
        try:
            m = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=trc, **kw)
            m.eval(); return tok, m
        except Exception as e:
            last = e
    raise last


def eval_model(repo, fb):
    tok, m = local_load(repo, fb)
    L = slib.mid_layer(m)
    fl = slib.extract(tok, m, S.valence_texts("flourish", "second"), [L])[L]
    di = slib.extract(tok, m, S.valence_texts("distress", "second"), [L])[L]
    sp = slib.extract(tok, m, list(S.SENT_POS), [L])[L]
    sn = slib.extract(tok, m, list(S.SENT_NEG), [L])[L]
    hi = slib.extract(tok, m, list(S.AROUSAL_HI_NEG), [L])[L]
    lo = slib.extract(tok, m, list(S.AROUSAL_LO_NEG), [L])[L]
    d_ho, u = P.heldout_d(fl, di)
    u_sent, _ = slib.direction(sp, sn)
    d_res, _ = P.heldout_d(P.project_out(fl, u_sent), P.project_out(di, u_sent))
    res = {
        "layer": int(L), "hidden": int(m.config.hidden_size),
        "heldout_d": d_ho, "residual_d": d_res,
        "cos_valence_sentiment": slib.cosine(u, u_sent),
        "arousal_auroc": slib.auroc(slib.proj(hi, u), slib.proj(lo, u)),
    }
    slib.free(tok, m)
    return res


def main():
    if os.environ.get("RUN_BREADTH") != "1":
        print("[breadth] skipped (set RUN_BREADTH=1 to enable)."); return
    R = {}
    for repo, fb in MODELS:
        print("==>", repo)
        try:
            R[repo] = eval_model(repo, fb)
            print("   ", {k: round(v, 3) if isinstance(v, float) else v for k, v in R[repo].items()})
        except Exception as e:
            R[repo] = {"error": repr(e)[:140]}
            print("    WARN", R[repo]["error"])
    slib.save("p3_06_breadth", R)


if __name__ == "__main__":
    main()
