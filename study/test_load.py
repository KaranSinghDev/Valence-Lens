import slib, config

R = slib.Rec()
for tag, (repo, fb) in config.MODELS.items():
    try:
        tok, m = slib.load_causal(repo, fb)
        txt = slib.generate(tok, m, "Say hello in one word.", max_new_tokens=4)
        R(f"{tag} load+forward+gen", True,
          f"layers={m.config.num_hidden_layers} hidden={m.config.hidden_size} out={txt.strip()!r}")
        slib.free(tok, m)
    except Exception as e:
        R(f"{tag} load+forward+gen", False, repr(e)[:130])
R.done()
