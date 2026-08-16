#!/usr/bin/env python3
"""Phase 1: fetch every model/asset the valence-probe experiments need.

Network only, no GPU, no torch. Idempotent and resumable: re-run to resume
partial downloads or retry failures. Required set runs by default; set
DL_OPTIONAL=1 to also pull the heavy optional models.

Requires a Hugging Face login only if a gated repo is added later; all repos
below are public. Login once with: huggingface-cli login
"""
import os
import sys
import time
import shutil

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import snapshot_download, scan_cache_dir

REQUIRED = [
    "Qwen/Qwen2.5-7B-Instruct",                                    # headline model
    "Qwen/Qwen2.5-1.5B-Instruct",                                  # cross-scale + fast dev
    "Qwen/Qwen2.5-1.5B",                                           # base, developmental
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",                         # cross-family transfer
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english",  # sentiment signal
]

OPTIONAL = [
    "Qwen/Qwen2.5-7B",                 # base 7B, developmental headline (~15 GB)
    "microsoft/Phi-3.5-mini-instruct", # second cross-family (~7.6 GB)
]

# framework files never used at inference; skip to save disk (all repos ship safetensors)
IGNORE = ["*.bin", "*.pth", "*.pt", "*.ckpt", "*.onnx", "*.onnx_data",
          "*.msgpack", "*.h5", "*.tflite", "*.gguf"]

MAX_TRIES = 6


def fetch(repo):
    for attempt in range(1, MAX_TRIES + 1):
        try:
            return snapshot_download(repo_id=repo, ignore_patterns=IGNORE)
        except Exception as e:
            wait = min(60, 5 * attempt)
            msg = str(e).splitlines()[0][:140] if str(e) else ""
            print(f"    [try {attempt}/{MAX_TRIES}] {type(e).__name__}: {msg} -> retry in {wait}s")
            time.sleep(wait)
    return None


def verify(repo):
    try:
        snapshot_download(repo_id=repo, ignore_patterns=IGNORE, local_files_only=True)
        return True
    except Exception:
        return False


def cache_sizes():
    sizes = {}
    try:
        for r in scan_cache_dir().repos:
            sizes[r.repo_id] = r.size_on_disk
    except Exception:
        pass
    return sizes


def main():
    dl_opt = os.environ.get("DL_OPTIONAL", "0") == "1"
    todo = REQUIRED + (OPTIONAL if dl_opt else [])

    free_gb = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
    print(f"free disk on home: {free_gb:.1f} GB")
    print(f"repos to fetch: {len(todo)}  (optional={'on' if dl_opt else 'off'})\n")

    results = []
    t0 = time.time()
    for repo in todo:
        print(f"==> {repo}")
        s = time.time()
        path = fetch(repo)
        status = "OK" if (path and verify(repo)) else ("INCOMPLETE" if path else "FAILED")
        dt = time.time() - s
        results.append((repo, status, dt))
        print(f"    {status} in {dt:.0f}s\n")

    sizes = cache_sizes()
    print("=" * 74)
    total = 0.0
    for repo, status, dt in results:
        sz = sizes.get(repo, 0) / 1e9
        total += sz
        print(f"{status:11} {sz:7.2f} GB {dt:7.0f}s  {repo}")
    print("-" * 74)
    print(f"matched cache size: {total:.2f} GB | wall {time.time() - t0:.0f}s")

    bad = [r for r, st, _ in results if st != "OK"]
    if bad:
        print("\nRE-RUN to resume/retry:")
        for r in bad:
            print("  -", r)
        sys.exit(1)
    print("\nALL DOWNLOADS COMPLETE.")


if __name__ == "__main__":
    main()
