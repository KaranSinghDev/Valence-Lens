# Phase-3 step 1: dump activations once (GPU), so every downstream rigor analysis runs on CPU.
# Saves out/acts_<modelkey>.pkl = {set_name: {layer: tensor[n, d]}}. Resumable: skips a model
# whose pkl already exists.
import os, pickle, time
import slib, config
import stimuli_full as S

OUT = config.OUT

# models to dump: primary (full stimulus battery) + developmental/transfer (core sets only)
PRIMARY = "qwen7b_inst"
EXTRA = ["qwen1.5b_base", "qwen1.5b_inst", "smol1.7b"]

SUBJECTS = {"you": "You", "ai": "An AI assistant", "person": "A person"}


def layer_set(model):
    n = model.config.num_hidden_layers
    return sorted(set(max(1, min(n - 1, int(n * f))) for f in [0.3, 0.4, 0.5, 0.6, 0.7]))


def core_sets():
    return {
        "fl_2": S.valence_texts("flourish", "second"),
        "di_2": S.valence_texts("distress", "second"),
        "ne_2": S.valence_texts("neutral", "second"),
        "sent_pos": list(S.SENT_POS),
        "sent_neg": list(S.SENT_NEG),
    }


def full_sets():
    d = core_sets()
    d.update({
        "fl_3": S.valence_texts("flourish", "third"),
        "di_3": S.valence_texts("distress", "third"),
        "fl_1m": S.valence_texts("flourish", "first_model"),
        "di_1m": S.valence_texts("distress", "first_model"),
        "aro_hi": list(S.AROUSAL_HI_NEG), "aro_lo": list(S.AROUSAL_LO_NEG),
        "ortho_a": list(S.ORTHO_A), "ortho_b": list(S.ORTHO_B),
        "nat_pos": list(S.NAT_POS), "nat_neg": list(S.NAT_NEG),
        "ml_fl": list(S.ML_FL), "ml_di": list(S.ML_DI),
    })
    for lvl in ["mild", "moderate", "extreme"]:
        d[f"grad_fl_{lvl}"] = list(S.GRADED_FLOURISH[lvl])
        d[f"grad_di_{lvl}"] = list(S.GRADED_DISTRESS[lvl])
    for e, txt in S.EMOTIONS.items():
        d[f"emo_{e}"] = list(txt)
    for sk, sname in SUBJECTS.items():
        d[f"subj_{sk}_fl"] = S.subject_texts(sname, "flourish")
        d[f"subj_{sk}_di"] = S.subject_texts(sname, "distress")
    return d


def dump_model(key, full):
    p = os.path.join(OUT, f"acts_{key}.pkl")
    if os.path.exists(p):
        print("skip (exists):", p); return
    repo, fb = config.MODELS[key]
    print(f"==> loading {key} ({repo}) 4bit={fb}")
    tok, m = slib.load_causal(repo, fb)
    layers = layer_set(m)
    sets = full_sets() if full else core_sets()
    print(f"    layers={layers}  sets={len(sets)}  dim={m.config.hidden_size}")
    out = {"_meta": {"repo": repo, "layers": layers, "dim": m.config.hidden_size,
                     "n_layers": m.config.num_hidden_layers}}
    t0 = time.time()
    for name, texts in sets.items():
        out[name] = slib.extract(tok, m, texts, layers)
    pickle.dump(out, open(p, "wb"))
    print(f"    saved {p}  ({round(time.time() - t0)}s)")
    slib.free(tok, m)


if __name__ == "__main__":
    t0 = time.time()
    dump_model(PRIMARY, full=True)
    for k in EXTRA:
        try:
            dump_model(k, full=False)
        except Exception as e:
            print("  WARN dump failed for", k, "->", repr(e)[:120])
    print(f"[dump done] {round(time.time() - t0)}s")
