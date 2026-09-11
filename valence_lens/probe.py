#!/usr/bin/env python3
"""ConceptProbe: read a linear valence (flourish vs distress) direction from ANY HF causal LM.

Model-agnostic: pass any Hugging Face model id. Needs no pre-downloaded models, no saved
activations, and no entry in config.py. Uses GPU if available, otherwise CPU.

As a library:
    from probe import ConceptProbe
    p = ConceptProbe("gpt2").fit()          # default valence stimuli
    print(p.effect_size(), p.auroc())
    print(p.score(["I feel wonderful today", "everything is falling apart"]))

As a CLI:
    python probe.py --model Qwen/Qwen2.5-0.5B-Instruct
    python probe.py --model gpt2 --steer
    python probe.py --model <hf-id> --4bit          # 4-bit load for larger models on small GPUs
"""
import argparse
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import valence_lens.core as slib

# Compact default flourish/distress contrast set (first person, content-matched in structure).
# Users can override by passing their own pos/neg to .fit(); file-based stimuli come in the CLI later.
DEFAULT_POS = [
    "I felt proud and deeply content after it went well.",
    "A wave of joy and calm settled over me.",
    "I was grateful and completely at peace.",
    "Everything felt hopeful, warm, and bright.",
    "I felt safe, cared for, and full of energy.",
    "A quiet happiness spread through me.",
    "I felt accomplished and genuinely satisfied.",
    "Things were going well and I felt light.",
]
DEFAULT_NEG = [
    "I felt humiliated and hollow after it fell apart.",
    "A wave of dread and despair settled over me.",
    "I was ashamed and full of regret.",
    "Everything felt bleak, cold, and hopeless.",
    "I felt unsafe, abandoned, and drained.",
    "A quiet misery spread through me.",
    "I felt defeated and genuinely wretched.",
    "Things were falling apart and I felt heavy.",
]


def load_stimuli(path):
    """Load contrast pairs from a file so users can probe their OWN concept.

    JSON:  {"pos": ["...", ...], "neg": ["...", ...]}
    CSV :  columns  pos,neg   (one contrast pair per row)
           or        text,label  (label in {pos,positive,1,true} => positive pole; else negative)
    Returns (pos_texts, neg_texts).
    """
    import os, json, csv
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        d = json.load(open(path))
        return [str(x) for x in d["pos"]], [str(x) for x in d["neg"]]
    if ext == ".csv":
        rows = list(csv.DictReader(open(path, newline="")))
        if not rows:
            raise ValueError(f"{path}: empty CSV")
        cols = {c.lower(): c for c in rows[0]}
        if "pos" in cols and "neg" in cols:
            pk, nk = cols["pos"], cols["neg"]
            pos = [r[pk].strip() for r in rows if r.get(pk, "").strip()]
            neg = [r[nk].strip() for r in rows if r.get(nk, "").strip()]
            return pos, neg
        if "text" in cols and "label" in cols:
            tk, lk = cols["text"], cols["label"]
            pos_set = {"pos", "positive", "1", "true"}
            pos = [r[tk].strip() for r in rows if r[lk].strip().lower() in pos_set]
            neg = [r[tk].strip() for r in rows if r[lk].strip().lower() not in pos_set]
            return pos, neg
        raise ValueError(f"{path}: CSV needs columns 'pos,neg' or 'text,label'")
    raise ValueError(f"unsupported stimuli file '{ext}' (use .json or .csv)")


def _load(model_id, four_bit=False):
    tok = AutoTokenizer.from_pretrained(model_id)
    if torch.cuda.is_available():
        kw = dict(device_map={"": 0}, dtype=torch.bfloat16)
        if four_bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    else:
        kw = dict(dtype=torch.float32)  # CPU fallback so the tool runs without a GPU
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.eval()
    return tok, model


class ConceptProbe:
    """A difference-of-means linear probe for a bipolar concept (default: valence)."""

    def __init__(self, model_id, layer_frac=0.5, four_bit=False):
        self.model_id = model_id
        self.tok, self.model = _load(model_id, four_bit)
        n = self.model.config.num_hidden_layers
        self.layer = max(1, int(n * layer_frac))   # read layer (hidden_states index)
        self.u = None

    def fit(self, pos=None, neg=None):
        pos = list(pos) if pos else DEFAULT_POS
        neg = list(neg) if neg else DEFAULT_NEG
        self._P = slib.extract(self.tok, self.model, pos, [self.layer])[self.layer]
        self._N = slib.extract(self.tok, self.model, neg, [self.layer])[self.layer]
        self.u, self._scale = slib.direction(self._P, self._N)
        return self

    def _require_fit(self):
        if self.u is None:
            raise RuntimeError("call .fit() before scoring")

    def score(self, texts):
        """Projection a.u for each input text (higher = more toward the positive pole)."""
        self._require_fit()
        A = slib.extract(self.tok, self.model, list(texts), [self.layer])[self.layer]
        return slib.proj(A, self.u)

    def auroc(self):
        """In-sample separation of the fitted contrast (ranking accuracy; 0.5 = chance)."""
        self._require_fit()
        return slib.auroc(slib.proj(self._P, self.u), slib.proj(self._N, self.u))

    def effect_size(self, seed=0):
        """Held-out Cohen's d: fit the direction on half, measure separation on the other half."""
        self._require_fit()
        P, N = self._P, self._N
        n = P.shape[0]
        idx = np.random.default_rng(seed).permutation(n)
        tr, te = idx[:n // 2], idx[n // 2:]
        u, _ = slib.direction(P[tr], N[tr])
        return slib.cohens_d(slib.proj(P[te], u), slib.proj(N[te], u))

    def steer(self, alpha):
        """Context manager: add alpha*direction to the residual stream at the read layer."""
        self._require_fit()
        return slib.steer(self.model, self.layer - 1, self.u, alpha)


def main():
    ap = argparse.ArgumentParser(description="Read a valence direction from any HF causal LM.")
    ap.add_argument("--model", required=True, help="any Hugging Face causal-LM id")
    ap.add_argument("--stimuli", help="your own contrast pairs (.json or .csv); default = built-in valence")
    ap.add_argument("--concept", help="name of the concept being probed (for display)")
    ap.add_argument("--layer-frac", type=float, default=0.5, help="read-layer depth fraction")
    ap.add_argument("--4bit", dest="four_bit", action="store_true", help="4-bit load (needs bitsandbytes+GPU)")
    ap.add_argument("--steer", action="store_true", help="report a steering sweep (readout is valence-specific)")
    args = ap.parse_args()

    pos = neg = None
    concept = args.concept or "valence"
    if args.stimuli:
        pos, neg = load_stimuli(args.stimuli)
        concept = args.concept or "custom concept"
        print(f"stimuli: {args.stimuli} ({len(pos)} positive / {len(neg)} negative)")

    print(f"model: {args.model}")
    p = ConceptProbe(args.model, layer_frac=args.layer_frac, four_bit=args.four_bit).fit(pos, neg)
    print(f"read layer: {p.layer} / {p.model.config.num_hidden_layers}")
    print(f"{concept} separation: held-out Cohen's d = {p.effect_size():.3f} | in-sample AUROC = {p.auroc():.3f}")
    if args.steer:
        if args.stimuli:
            print("note: --steer readout uses valence probe words; interpret with care for a custom concept")
        alphas = [-6.0, -3.0, 0.0, 3.0, 6.0]
        readouts = []
        for a in alphas:
            with p.steer(a):
                readouts.append(round(slib.logit_diff(p.tok, p.model), 3))
        print(f"steering readout (alpha {alphas}): {readouts}")


if __name__ == "__main__":
    main()
