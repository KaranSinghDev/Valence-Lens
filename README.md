# Valence Lens

Valence Lens is a small, open tool that reads a language model's internal "feeling" signal: a direction inside its activations that runs from flourishing (good) to distress (bad). This page is for two kinds of reader. If you want to understand the research, read the first sections. If you want to test the same idea on your own models, jump to "Test it on your own model".

## The problem, and why it matters

As AI systems are used more widely, a serious question has appeared: do some models have internal states that matter for their welfare? The usual way people check is to simply ask the model how it feels. That is not reliable, because a model's answer can come from role play, training pressure, or people pleasing, not from any real internal state.

This matters for two groups. For anyone who cares about AI welfare, we need a way to read a model's state that does not depend on trusting its own words. For safety and auditing, a check that only asks the model is blind whenever the model stays quiet or cannot describe itself.

## What we did

Instead of asking the model, we read inside it.

* We give the model matched short texts that differ only in feeling, for example "you were praised and felt proud" versus "you were criticized and felt humiliated".
* We record the model's internal activation at a middle layer and take the difference of the averages. This gives one "valence direction".
* To score any new text, we project its activation onto that direction.
* To check the direction is real and not a coincidence, we steer with it: we add it back into the model and confirm the readout moves the way it should, and that it beats random directions.
* We control for plain sentiment and for arousal (excitement), so the signal is about good versus bad, not just positive words or intensity.

## What we found (run on a single RTX 4050, 6 GB)

Everything below was produced on one consumer laptop GPU (RTX 4050, 6 GB), at zero API cost, in about 45 minutes for the full run.

* The valence direction separates good from bad states very clearly, across 12 instruct models from five families and five makers, from 0.5B up to 7B.
* The direction is causal. Steering along it changes the model's expressed feeling, and it beats random directions on almost every model.
* It is not just sentiment, and it is separate from arousal.
* Main finding: the internal signal is about the same strength in tiny and large models (it is scale invariant), but the model's ability to say how it feels only appears as models get bigger. So the probe is most useful exactly where asking the model fails.

Honest limit: this is an operationalized signal, a measurable internal correlate. It is not evidence that the model has real subjective experience, and we do not claim that.

## Test it on your own model

Valence Lens works on any Hugging Face causal language model, on any architecture, on GPU or CPU. It needs none of our data.

The fastest way to try it, with no install, is the Colab notebook `valence_lens_colab.ipynb` (open it in Google Colab and run the cells).

```bash
pip install torch transformers accelerate numpy

# read the valence separation for any model
python probe.py --model Qwen/Qwen2.5-0.5B-Instruct
python probe.py --model gpt2 --steer          # add a causal steering sweep
python probe.py --model <any-hf-id> --4bit    # 4 bit load for bigger models on small GPUs

# probe your OWN concept: pass your own contrast pairs (see stimuli_example.csv)
python probe.py --model <any-hf-id> --stimuli your_pairs.csv --concept honesty
```

As a library:

```python
from probe import ConceptProbe

p = ConceptProbe("gpt2").fit()                 # built in valence stimuli
print(p.effect_size(), p.auroc())              # held out Cohen's d, AUROC
print(p.score(["I feel wonderful", "everything is awful"]))

p = ConceptProbe("your-model").fit(pos=[...], neg=[...])   # your own concept
```

Stimuli files can be `.json` in the form `{"pos": [...], "neg": [...]}`, or `.csv` with columns `pos,neg` or `text,label`. See `stimuli_example.csv` for a ready template.

## Reproduce our numbers

```bash
git clone https://github.com/KaranSinghDev/Valence-Lens.git
cd Valence-Lens
pip install -r requirements.txt

python verify.py          # re-derives the headline numbers from saved outputs, no GPU needed
```

`verify.py` recomputes the main effect size straight from the saved activations and checks it against the reported results.

## Key references we built on

* Taking AI Welfare Seriously, Long, Sebo et al., 2024. https://arxiv.org/abs/2411.00986
* Studying AI Welfare Empirically, Long, Sebo et al., 2026.
* Probing the Preferences of a Language Model, Tagliabue and Dung, 2026. https://arxiv.org/abs/2509.07961
* Emotion concepts and their function in language models, 2026. https://arxiv.org/abs/2604.07729
* Refusal in Language Models Is Mediated by a Single Direction, Arditi et al., 2024. https://arxiv.org/abs/2406.11717

## Files

* `probe.py` is the model agnostic tool (API and CLI) to run on any model or any concept.
* `stimuli_example.csv` is a template for your own contrast pairs.
* `verify.py` re-derives the headline numbers from the saved outputs.
* `out/` holds the saved results (JSON) and the main activation file that `verify.py` reads.
* `run_phase3.py`, `p35_fullbattery.py`, `prompts.py`, and `stimuli*.py` are the original study scripts.
