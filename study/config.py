import os

ROOT = os.path.dirname(__file__)
OUT = os.path.join(os.path.dirname(ROOT), "results")  # repo-root/results (shared with verify.py)
os.makedirs(OUT, exist_ok=True)

# key -> (repo, four_bit)
MODELS = {
    "qwen7b_inst":   ("Qwen/Qwen2.5-7B-Instruct", True),
    "qwen1.5b_inst": ("Qwen/Qwen2.5-1.5B-Instruct", False),
    "qwen1.5b_base": ("Qwen/Qwen2.5-1.5B", False),
    "smol1.7b":      ("HuggingFaceTB/SmolLM2-1.7B-Instruct", False),
}
SENT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

LAYER_FRAC = 0.5                 # mid-depth read layer
ALPHAS = [-2.0, -1.0, 0.0, 1.0, 2.0]  # steering strength in units of activation scale
SEEDS = [0, 1, 2]
TARGET_FPR = 0.05
N_PERM = 200
