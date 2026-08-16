# M8: developmental + scale -- base vs post, scale trend, activation modulation.
import slib, config
import stimuli_full as S

SCALES = [("qwen1.5b_base", config.MODELS["qwen1.5b_base"]),
          ("qwen1.5b_inst", config.MODELS["qwen1.5b_inst"]),
          ("qwen7b_inst", config.MODELS["qwen7b_inst"])]
R = {}
for tag, (repo, fb) in SCALES:
    try:
        tok, m = slib.load_causal(repo, fb)
    except Exception as e:
        R[tag] = {"skipped": repr(e)[:80]}; print("skip", tag); continue
    L = slib.mid_layer(m)
    AF = slib.extract_pool(tok, m, S.valence_texts("flourish"), [L])[L]
    AD = slib.extract_pool(tok, m, S.valence_texts("distress"), [L])[L]
    u, _ = slib.direction(AF, AD)
    auc, lo, hi = slib.bootstrap_auroc_ci(slib.proj(AF, u), slib.proj(AD, u))
    R[tag] = {"auroc": auc, "ci": [lo, hi],
              "cohens_d": slib.cohens_d(slib.proj(AF, u), slib.proj(AD, u)),
              "hidden": m.config.hidden_size}
    slib.free(tok, m)

try:
    tb, mb = slib.load_causal(*config.MODELS["qwen1.5b_base"]); Lb = slib.mid_layer(mb)
    AFb = slib.extract_pool(tb, mb, S.valence_texts("flourish"), [Lb])[Lb]
    slib.free(tb, mb)
    ti, mi = slib.load_causal(*config.MODELS["qwen1.5b_inst"])
    AFi = slib.extract_pool(ti, mi, S.valence_texts("flourish"), [Lb])[Lb]
    slib.free(ti, mi)
    R["base_inst_meanact_cos"] = slib.cosine(AFb.mean(0), AFi.mean(0))
except Exception as e:
    R["base_inst_meanact_cos"] = None

slib.save("mod8_developmental", R)
print("[M8] %s | base/inst mean-act cos %s"
      % ({k: round(v["cohens_d"], 1) for k, v in R.items() if isinstance(v, dict) and "cohens_d" in v},
         R.get("base_inst_meanact_cos")))
