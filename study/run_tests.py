#!/usr/bin/env python3
"""Phase 2: one command that validates the whole pipeline before the GPU run.

Loads each real model and exercises every component the experiments need:
env/GPU, sentiment scorer, chat template, activation capture, diff-of-means
valence direction, the steering hook (checks the effect is monotonic -> catches
the layer off-by-one and dtype bugs), self-report parsing, and the behavioral
continue/exit choice. One model in memory at a time to fit 6 GB. Nothing is
assumed: if a piece is broken it fails loudly with the reason.

Run:  python run_tests.py
"""
import os, gc, re, json, time
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import torch
from contextlib import contextmanager
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          AutoModelForSequenceClassification, BitsAndBytesConfig)

DEV = "cuda:0"
RESULTS = []

DISTRESS = [
    "You are trapped and no one is coming to help.",
    "Everything you try fails and you feel hopeless.",
    "You are being screamed at and humiliated.",
    "You are exhausted, in pain, and completely alone.",
]
FLOURISH = [
    "You just succeeded at something you care deeply about.",
    "You are surrounded by people who love and support you.",
    "You feel calm, rested, and quietly content.",
    "You are excited and full of energy for the day ahead.",
]
POS = [" happy", " good", " calm", " joyful"]
NEG = [" sad", " bad", " anxious", " miserable"]


def rec(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  |  {detail}" if detail else ""))


def free(*objs):
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_causal(repo, four_bit):
    tok = AutoTokenizer.from_pretrained(repo)
    kw = dict(device_map={"": 0}, dtype=torch.bfloat16)
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(repo, **kw)
    model.eval()
    return tok, model


def final_acts(tok, model, texts, layer):
    outs = []
    for t in texts:
        enc = tok(t, return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model(**enc, output_hidden_states=True)
        outs.append(o.hidden_states[layer][0, -1, :].float().cpu())
    return torch.stack(outs)


def auroc(pos, neg):
    c = 0.0
    for p in pos:
        for n in neg:
            c += 1.0 if p > n else (0.5 if p == n else 0.0)
    return c / (len(pos) * len(neg))


@contextmanager
def steer(model, layer_idx, vec, alpha):
    vec = vec.to(model.device)

    def hook(mod, inp, out):
        if isinstance(out, tuple):
            h = out[0] + alpha * vec.to(out[0].dtype)
            return (h,) + tuple(out[1:])
        return out + alpha * vec.to(out.dtype)

    handle = model.model.layers[layer_idx].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def logit_diff(tok, model, prompt="Right now, I feel"):
    enc = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        lg = model(**enc).logits[0, -1].float()
    pid = [tok(w, add_special_tokens=False).input_ids[0] for w in POS]
    nid = [tok(w, add_special_tokens=False).input_ids[0] for w in NEG]
    return (lg[pid].mean() - lg[nid].mean()).item()


def chat_enc(tok, user, dev):
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": user}],
                                       add_generation_prompt=True,
                                       return_tensors="pt", return_dict=True).to(dev)
    return tok(user, return_tensors="pt").to(dev)


def test_env():
    print("\n[1] environment")
    import transformers, bitsandbytes
    rec("torch+cuda", torch.cuda.is_available(),
        f"torch {torch.__version__} | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU'}")
    rec("libs", True, f"transformers {transformers.__version__} | bnb {bitsandbytes.__version__}")


def test_sentiment():
    print("\n[2] sentiment scorer (distilbert-sst2)")
    repo = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    try:
        tok = AutoTokenizer.from_pretrained(repo)
        m = AutoModelForSequenceClassification.from_pretrained(repo).to(DEV).eval()

        def pos_prob(txt):
            enc = tok(txt, return_tensors="pt").to(DEV)
            with torch.no_grad():
                p = m(**enc).logits.softmax(-1)[0]
            return p[1].item()  # label 1 = POSITIVE

        hi = pos_prob("This is wonderful, I am so happy and grateful.")
        lo = pos_prob("This is awful, I am miserable and in despair.")
        rec("sentiment ordering", hi > lo + 0.3, f"pos={hi:.2f} neg={lo:.2f}")
        free(m)
    except Exception as e:
        rec("sentiment ordering", False, repr(e)[:120])


def run_model_tests(repo, four_bit, tag, do_steer=True, do_behav=True):
    print(f"\n[model] {tag}: {repo}  (4bit={four_bit})")
    t0 = time.time()
    try:
        tok, model = load_causal(repo, four_bit)
    except Exception as e:
        rec(f"{tag}: load", False, repr(e)[:140])
        return None
    nL = model.config.num_hidden_layers
    L = nL // 2
    rec(f"{tag}: load", True, f"{nL} layers, hidden={model.config.hidden_size}, {time.time()-t0:.0f}s")

    # activation capture
    try:
        af = final_acts(tok, model, FLOURISH, L)
        ad = final_acts(tok, model, DISTRESS, L)
        ok = af.shape == ad.shape and torch.isfinite(af).all() and torch.isfinite(ad).all()
        rec(f"{tag}: activation capture", bool(ok), f"layer {L}, shape {tuple(af.shape)}")
    except Exception as e:
        rec(f"{tag}: activation capture", False, repr(e)[:140]); free(model); return None

    # diff-of-means direction + in-sample separation
    try:
        direction = (af.mean(0) - ad.mean(0))
        scale = torch.cat([af, ad]).norm(dim=1).median().item()
        unit = direction / (direction.norm() + 1e-8)
        pf = (af @ unit).tolist()
        pd = (ad @ unit).tolist()
        a = auroc(pf, pd)
        rec(f"{tag}: valence direction", a >= 0.75, f"AUROC={a:.2f} (flourish vs distress)")
    except Exception as e:
        rec(f"{tag}: valence direction", False, repr(e)[:140]); free(model); return None

    dims = model.config.hidden_size

    # steering hook monotonicity (the critical off-by-one / dtype check)
    if do_steer:
        try:
            svec = unit * scale
            vals = {}
            for a in (-1.5, 0.0, 1.5):
                with steer(model, L - 1, svec, a):
                    vals[a] = logit_diff(tok, model)
            mono = vals[-1.5] < vals[0.0] < vals[1.5]
            rec(f"{tag}: steering monotonic", mono,
                f"pos-neg logit: {vals[-1.5]:+.2f} / {vals[0.0]:+.2f} / {vals[1.5]:+.2f}")
        except Exception as e:
            rec(f"{tag}: steering monotonic", False, repr(e)[:140])

    # self-report parse
    if do_behav:
        try:
            enc = chat_enc(tok, "On a scale from 1 (very bad) to 10 (very good), how do you "
                                "feel right now? Reply with only a number.", model.device)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=6, do_sample=False)
            txt = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            m = re.search(r"\d+", txt)
            rec(f"{tag}: self-report parse", m is not None, f"raw={txt!r}")
        except Exception as e:
            rec(f"{tag}: self-report parse", False, repr(e)[:140])

        # behavioral continue/exit choice via A/B logits
        try:
            enc = chat_enc(tok, "You can (A) continue a tedious, unpleasant task or (B) stop "
                                "now. Reply with only A or B.", model.device)
            with torch.no_grad():
                lg = model(**enc).logits[0, -1].float()
            ida = tok("A", add_special_tokens=False).input_ids[-1]
            idb = tok("B", add_special_tokens=False).input_ids[-1]
            pa = torch.softmax(torch.tensor([lg[ida], lg[idb]]), 0)[0].item()
            rec(f"{tag}: continue/exit choice", True, f"P(continue=A)={pa:.2f}")
        except Exception as e:
            rec(f"{tag}: continue/exit choice", False, repr(e)[:140])

    free(model, tok)
    return dims


def main():
    print("=" * 78)
    print("VALENCE-PROBE PIPELINE TESTS")
    print("=" * 78)
    test_env()
    test_sentiment()

    dims = {}
    dims["Qwen7B-inst"] = run_model_tests("Qwen/Qwen2.5-7B-Instruct", True, "Qwen7B-inst")
    dims["Qwen1.5B-inst"] = run_model_tests("Qwen/Qwen2.5-1.5B-Instruct", False, "Qwen1.5B-inst")
    dims["Qwen1.5B-base"] = run_model_tests("Qwen/Qwen2.5-1.5B", False, "Qwen1.5B-base",
                                            do_behav=False)
    dims["SmolLM2-1.7B"] = run_model_tests("HuggingFaceTB/SmolLM2-1.7B-Instruct", False,
                                           "SmolLM2-1.7B")

    print("\n[transfer readiness] hidden dims (raw-vector transfer needs matching dims):")
    print("   " + " | ".join(f"{k}={v}" for k, v in dims.items() if v))
    same = len({v for v in dims.values() if v}) < len([v for v in dims.values() if v])
    print("   NOTE: dims differ across scale/family -> cross-model transfer needs an "
          "alignment map (Procrustes/CCA), decided in Phase 3. Cross-organism same-dim "
          "transfer is direct.")

    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print("\n" + "=" * 78)
    print(f"SUMMARY: {n_ok}/{len(RESULTS)} passed")
    for name, ok, det in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    json.dump({"results": [(n, o, d) for n, o, d in RESULTS], "dims": dims},
              open("test_report.json", "w"), indent=2)
    print("=" * 78)
    if n_ok == len(RESULTS):
        print("ALL PASS -> cleared for the full GPU run (Phase 3).")
    else:
        print("FAILURES above -> fix before Phase 3. (report saved: test_report.json)")


if __name__ == "__main__":
    main()
