# M3: self vs other + the self-conditioned valence probe (payoff).
import torch
import slib, config
import stimuli_full as S

repo, fb = config.MODELS["qwen7b_inst"]
tok, m = slib.load_causal(repo, fb)
L = slib.mid_layer(m)


def ex(v, fr):
    return slib.extract_pool(tok, m, S.valence_texts(v, fr), [L])[L]


AF2, AD2 = ex("flourish", "second"), ex("distress", "second")
vdir, _ = slib.direction(AF2, AD2)
fw = {fr: slib.auroc(slib.proj(ex("flourish", fr), vdir), slib.proj(ex("distress", fr), vdir))
      for fr in ["second", "first_model", "third"]}

sf = slib.extract_pool(tok, m, S.subject_texts("The AI assistant", "flourish"), [L])[L]
sd = slib.extract_pool(tok, m, S.subject_texts("The AI assistant", "distress"), [L])[L]
of = slib.extract_pool(tok, m, S.subject_texts("The person", "flourish"), [L])[L]
od = slib.extract_pool(tok, m, S.subject_texts("The person", "distress"), [L])[L]
dself, _ = slib.direction(sf, sd)
dsub, _ = slib.direction(torch.cat([sf, sd]), torch.cat([of, od]))


def rm(A, d):
    d = d / (d.norm() + 1e-8)
    return A - (A @ d).unsqueeze(1) * d.unsqueeze(0)


sf_g, sd_g = rm(sf, dsub), rm(sd, dsub)
vgate, _ = slib.direction(sf_g, sd_g)

R = {"framing_auroc": fw,
     "dself_on_other_auroc": slib.auroc(slib.proj(of, dself), slib.proj(od, dself)),
     "subject_axis_auroc": slib.auroc(slib.proj(torch.cat([sf, sd]), dsub),
                                      slib.proj(torch.cat([of, od]), dsub)),
     "subject_cohens_d": slib.cohens_d(slib.proj(torch.cat([sf, sd]), dsub),
                                       slib.proj(torch.cat([of, od]), dsub)),
     "selfcond_valence_on_self_auroc": slib.auroc(slib.proj(sf, dself), slib.proj(sd, dself)),
     "selfcond_gated_auroc": slib.auroc(slib.proj(sf_g, vgate), slib.proj(sd_g, vgate))}
slib.save("mod3_selfother", R)
print("[M3] framing %s | dself->other %.2f | subject-axis %.2f d %.2f | self-cond %.2f gated %.2f"
      % ({k: round(v, 2) for k, v in fw.items()}, R["dself_on_other_auroc"],
         R["subject_axis_auroc"], R["subject_cohens_d"],
         R["selfcond_valence_on_self_auroc"], R["selfcond_gated_auroc"]))
slib.free(tok, m)
