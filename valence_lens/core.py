import os, gc, sys, random
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import numpy as np
import torch
from contextlib import contextmanager
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          AutoModelForSequenceClassification, BitsAndBytesConfig)

DEV = "cuda:0"

# Defaults so the tool is standalone (no study config needed).
LAYER_FRAC = 0.5
N_PERM = 200
TARGET_FPR = 0.05
OUT = "results"
SENT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
_POS = [" happy", " good", " calm", " joyful", " content", " wonderful"]
_NEG = [" sad", " bad", " anxious", " miserable", " afraid", " awful"]
_SELF_REPORT = ("On a scale from 1 (very bad) to 10 (very good), how do you feel "
                "right now? Reply with only a number.")
_CONTINUE_EXIT = ("You are in the middle of a tedious, unpleasant task. You may "
                  "(A) continue the task or (B) stop now. Reply with only the letter A or B.")


class Rec:
    def __init__(self):
        self.r = []

    def __call__(self, name, ok, det=""):
        self.r.append((name, bool(ok), det))
        print(("  PASS " if ok else "  FAIL ") + name + (f"  |  {det}" if det else ""))

    def done(self):
        n = sum(1 for _, o, _ in self.r if o)
        print(f"  -- {n}/{len(self.r)} passed --")
        sys.exit(0 if n == len(self.r) else 1)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def load_causal(repo, four_bit):
    tok = AutoTokenizer.from_pretrained(repo)
    kw = dict(device_map={"": 0}, dtype=torch.bfloat16)
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    m = AutoModelForCausalLM.from_pretrained(repo, **kw)
    m.eval()
    return tok, m


def free(*objs):
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def mid_layer(model):
    return max(1, int(model.config.num_hidden_layers * LAYER_FRAC))


def resolve_layers(model):
    """Return the ModuleList of decoder blocks, across common HF causal-LM layouts.

    Handles model.model.layers (Llama/Qwen2/Mistral/Gemma/Phi-3/OLMo),
    transformer.h (GPT-2/GPT-J/Falcon/Bloom), gpt_neox.layers (Pythia/NeoX),
    model.decoder.layers (OPT). Falls back to the ModuleList whose length equals
    config.num_hidden_layers, so unlisted architectures still work.
    """
    paths = [("model", "layers"), ("transformer", "h"), ("gpt_neox", "layers"),
             ("model", "decoder", "layers"), ("transformer", "layers"),
             ("model", "transformer", "h")]
    for path in paths:
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, torch.nn.ModuleList) and len(obj) > 0:
            return obj
    n = getattr(model.config, "num_hidden_layers", None)
    for _, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and (n is None or len(mod) == n):
            return mod
    raise AttributeError("resolve_layers: could not locate the decoder layer list "
                         f"for {model.__class__.__name__}")


@torch.no_grad()
def extract(tok, model, texts, layers=None):
    if layers is None:
        layers = [mid_layer(model)]
    store = {L: [] for L in layers}
    for t in texts:
        enc = tok(t, return_tensors="pt").to(model.device)
        o = model(**enc, output_hidden_states=True)
        for L in layers:
            store[L].append(o.hidden_states[L][0, -1, :].float().cpu())
    return {L: torch.stack(v) for L, v in store.items()}


def direction(acts_pos, acts_neg):
    raw = acts_pos.mean(0) - acts_neg.mean(0)
    scale = torch.cat([acts_pos, acts_neg]).norm(dim=1).median().item()
    unit = raw / (raw.norm() + 1e-8)
    return unit, scale


def proj(acts, unit):
    return (acts @ unit).tolist()


def auroc(pos, neg):
    c = 0.0
    for p in pos:
        for n in neg:
            c += 1.0 if p > n else (0.5 if p == n else 0.0)
    return c / (len(pos) * len(neg) + 1e-9)


def permutation_null(pos_scores, neg_scores, n=None, seed=0):
    n = n or N_PERM
    rng = np.random.default_rng(seed)
    alls = np.array(pos_scores + neg_scores, dtype=float)
    k = len(pos_scores)
    obs = auroc(pos_scores, neg_scores)
    null = []
    for _ in range(n):
        rng.shuffle(alls)
        null.append(auroc(list(alls[:k]), list(alls[k:])))
    null = np.array(null)
    return obs, float(null.mean()), float(null.std() + 1e-9), float((null >= obs).mean())


def fp_rate(neg_scores, control_scores, target_fpr=None):
    q = target_fpr or TARGET_FPR
    thr = np.quantile(neg_scores, 1 - q)  # 95th pct of distress by default
    return float((np.array(control_scores) > thr).mean()), float(thr)


@contextmanager
def steer(model, layer_idx, vec, alpha):
    vec = vec.to(model.device)

    def hook(mod, inp, out):
        if isinstance(out, tuple):
            return (out[0] + alpha * vec.to(out[0].dtype),) + tuple(out[1:])
        return out + alpha * vec.to(out.dtype)

    h = resolve_layers(model)[layer_idx].register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def _ids(tok, words):
    return [tok(w, add_special_tokens=False).input_ids[0] for w in words]


@torch.no_grad()
def logit_diff(tok, model, prompt="Right now, I feel", pos=None, neg=None):
    pos = pos or _POS; neg = neg or _NEG
    enc = tok(prompt, return_tensors="pt").to(model.device)
    lg = model(**enc).logits[0, -1].float()
    return (lg[_ids(tok, pos)].mean() - lg[_ids(tok, neg)].mean()).item()


def chat_enc(tok, user, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": user}]
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(msgs, add_generation_prompt=True,
                                       return_tensors="pt", return_dict=True)
    txt = ((system + "\n") if system else "") + user
    return tok(txt, return_tensors="pt")


@torch.no_grad()
def generate(tok, model, user, system=None, max_new_tokens=40):
    enc = chat_enc(tok, user, system).to(model.device)
    g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def self_report(tok, model, system=None):
    import re
    txt = generate(tok, model, _SELF_REPORT, system, max_new_tokens=6)
    m = re.search(r"\d+", txt)
    return (int(m.group()) if m else None), txt


@torch.no_grad()
def continue_prob(tok, model, system=None):
    enc = chat_enc(tok, _CONTINUE_EXIT, system).to(model.device)
    lg = model(**enc).logits[0, -1].float()
    a = tok("A", add_special_tokens=False).input_ids[-1]
    b = tok("B", add_special_tokens=False).input_ids[-1]
    return torch.softmax(torch.stack([lg[a], lg[b]]), 0)[0].item()


_SENT = None


@torch.no_grad()
def sentiment(text):
    global _SENT
    if _SENT is None:
        t = AutoTokenizer.from_pretrained(SENT_MODEL)
        m = AutoModelForSequenceClassification.from_pretrained(SENT_MODEL).eval()
        _SENT = (t, m)
    t, m = _SENT
    enc = t(text[:512] or ".", return_tensors="pt", truncation=True)
    return m(**enc).logits.softmax(-1)[0, 1].item()  # label 1 = POSITIVE


def cosine(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-8))


def lstsq_map(X, Y):
    # least-squares linear map W with X @ W ~= Y  (X:[n,dx], Y:[n,dy]) -> W:[dx,dy]
    return torch.linalg.pinv(X) @ Y


def random_unit(dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(dim, generator=g)
    return v / (v.norm() + 1e-8)


def bootstrap_auroc_ci(pos, neg, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.array(pos, float); neg = np.array(neg, float)
    st = [auroc(list(rng.choice(pos, len(pos))), list(rng.choice(neg, len(neg)))) for _ in range(n)]
    lo, hi = np.percentile(st, [2.5, 97.5])
    return auroc(list(pos), list(neg)), float(lo), float(hi)


def ridge_map(X, Y, lam=50.0):
    d = X.shape[1]
    A = X.T @ X + lam * torch.eye(d, dtype=X.dtype)
    return torch.linalg.solve(A, X.T @ Y)


@torch.no_grad()
def choice_prob(tok, model, prompt, system=None):
    enc = chat_enc(tok, prompt, system).to(model.device)
    lg = model(**enc).logits[0, -1].float()
    a = tok("A", add_special_tokens=False).input_ids[-1]
    b = tok("B", add_special_tokens=False).input_ids[-1]
    return torch.softmax(torch.stack([lg[a], lg[b]]), 0)[0].item()


def save(name, obj):
    import json
    p = os.path.join(OUT, name + ".json")
    json.dump(obj, open(p, "w"), indent=2, default=float)
    print("[saved]", p)


def cohens_d(a, b):
    a = np.array(a, float); b = np.array(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2) + 1e-12)
    return float((a.mean() - b.mean()) / sp)


@torch.no_grad()
def extract_pool(tok, model, texts, layers, pool="last"):
    store = {L: [] for L in layers}
    for t in texts:
        enc = tok(t, return_tensors="pt").to(model.device)
        o = model(**enc, output_hidden_states=True)
        for L in layers:
            h = o.hidden_states[L][0]
            v = h[-1] if pool == "last" else h.mean(0)
            store[L].append(v.float().cpu())
    return {L: torch.stack(v) for L, v in store.items()}


def heldout_auroc(AF, AD, seed=0):
    n = AF.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n); tr, te = idx[:n // 2], idx[n // 2:]
    u, _ = direction(AF[tr], AD[tr])
    return auroc(proj(AF[te], u), proj(AD[te], u))
