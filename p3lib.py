# Shared Phase-3 analysis helpers (CPU). Built on slib primitives; no model loading here.
import os, pickle
import numpy as np
import torch
import slib, config


def acts_path(key):
    return os.path.join(config.OUT, f"acts_{key}.pkl")


def load_acts(key):
    return pickle.load(open(acts_path(key), "rb"))


def npproj(A, u):
    return np.array(slib.proj(A, u), dtype=float)


def heldout_d(AF, AD, seed=0):
    n = AF.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    tr, te = idx[:n // 2], idx[n // 2:]
    u, _ = slib.direction(AF[tr], AD[tr])
    return slib.cohens_d(slib.proj(AF[te], u), slib.proj(AD[te], u)), u


def cluster_boot_d(pf, pd, n=2000, seed=0):
    pf = np.array(pf, float); pd = np.array(pd, float)
    k = min(len(pf), len(pd)); pf, pd = pf[:k], pd[:k]
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        idx = rng.integers(0, k, k)
        out.append(slib.cohens_d(pf[idx], pd[idx]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(np.mean(out)), float(lo), float(hi)


def project_out(A, u):
    # remove the component of every row along unit vector u
    u = u / (u.norm() + 1e-8)
    return A - (A @ u).unsqueeze(1) * u.unsqueeze(0)


def placebo_d(AF, AD, n_seeds=30):
    dim = AF.shape[1]; ds = []
    for s in range(n_seeds):
        r = slib.random_unit(dim, seed=10_000 + s)
        ds.append(slib.cohens_d(slib.proj(AF, r), slib.proj(AD, r)))
    return ds


def z_vs_placebo(obs, placebo):
    p = np.array(placebo, float)
    return float((obs - p.mean()) / (p.std() + 1e-9)), float((np.abs(p) >= abs(obs)).mean())


def best_layer(acts, pos_key, neg_key):
    # choose read layer by held-out Cohen's d (AUROC is saturated, so use d)
    layers = sorted(acts[pos_key].keys())
    scored = []
    for L in layers:
        d, _ = heldout_d(acts[pos_key][L], acts[neg_key][L])
        scored.append((L, d))
    Lstar = max(scored, key=lambda x: x[1])[0]
    return Lstar, {int(L): float(d) for L, d in scored}
