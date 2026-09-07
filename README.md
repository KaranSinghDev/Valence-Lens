# Valence Lens: An Internal Valence Signal That Scales When Self-Report Does Not

[![Track](https://img.shields.io/badge/Track-Valence_&_Interpretability-blue)](#)
[![Hardware](https://img.shields.io/badge/Hardware-6GB_VRAM-green)](#)
[![Cost](https://img.shields.io/badge/API_Cost-$0-success)](#)

This repository contains the code, prompts, and experimental results for **Valence Lens**, an independent, open-weights valence probe developed for the Apart Digital Minds Research Sprint (August 2026).

## Abstract
Whether AI systems have welfare-relevant internal states is an open question that current methods probe mainly by asking the model. We introduce Valence Lens, an independent, open-weights probe that reads a linear flourish-versus-distress direction from a model’s residual stream via difference-of-means on content-matched contexts. 

Across 12 instruct models (5 architectures, 5 organizations, 0.5B–7B), the direction separates valence with a large effect, is causally efficacious, is orthogonal to arousal, and is not reducible to sentiment. **Our central finding is an asymmetry:** the internal signal is scale-invariant, whereas the model’s ability to verbalize or act on its valence emerges only with capability. 

## Impact & Deployment (Who this is for)
Valence Lens is designed as a cheap, independent welfare-audit primitive. A **third-party auditor, an internal safety team, or a regulator** can read a model’s valence signal directly from its internal activations without trusting the model's self-report, and without needing access to the model-maker's proprietary pipeline. Because the signal is scale-invariant, it works on small models that cannot verbalize their state at all—exactly where behavioral audits are blindest.

## Compute, Cost & Reproducibility
We explicitly designed this framework to be reproducible by independent researchers without massive compute budgets.
*   **Target Models:** 12 open-weights transformers (Qwen2.5, Llama-3.2, Gemma-2, Granite, Phi-3.5, OLMo-2).
*   **Hardware:** Consumer laptop (e.g., RTX 4050 6 GB VRAM). 7B models are run in 4-bit quantization.
*   **Wall-clock time:** ~45 minutes for the full 12-model battery.
*   **Total API Cost:** $0.00 (No hosted or closed-source models were used).

## Directory Structure
*   `download_all.py`: Network-resilient script to fetch the required HuggingFace models.
*   `run_phase3.py` / `p35_fullbattery.py`: Main experiment orchestration scripts.
*   `prompts.py` / `stimuli*.py`: The content-matched scenario datasets (flourish/distress/neutral, multi-language).
*   `out/`: Contains all parsed statistical results (`.json`), including causal steering convergence, internal vs. self-report AUCs, and cross-model transfer data.
*   `verify.py`: independently re-derives the headline numbers from the saved outputs. Run `python verify.py` from the repo root; it recomputes the separation effect size directly from the raw activations (`out/acts_qwen7b_inst.pkl`) and cross-checks the logged JSON results.

## Quick Start
```bash
# 1. Clone the repository and setup environment
git clone https://github.com/KaranSinghDev/Valence-Lens.git
cd Valence-Lens
pip install -r requirements.txt

# 2. Download the required open-weight models (~6.8 GB required minimum)
python download_all.py

# 3. Run the primary Phase 3 extraction and causal steering battery
python run_phase3.py

# 4. Run the 12-model generalizability battery
python p35_fullbattery.py

*Disclaimer: A steering-efficacious internal correlate is not evidence of subjective experience. Valence Lens reads an operationalized affect representation.*
