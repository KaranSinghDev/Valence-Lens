#!/usr/bin/env python3
"""Test bring-your-own-stimuli: users can probe THEIR OWN concept from a file.

Checks:
  - load_stimuli parses .csv (pos,neg), .csv (text,label), and .json to the same pairs.
  - ConceptProbe.fit() with user-supplied stimuli separates on a real model (gpt2),
    proving the tool is not tied to our built-in valence set.
Writes its temp files inside the repo dir (not /tmp) and cleans them up.

Run:  python tests/test_stimuli.py
"""
import os, sys, json, csv
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from valence_lens import ConceptProbe, load_stimuli
POS = ["the meeting was scheduled for nine",
       "please submit the report by friday",
       "the function returns an integer value",
       "turn left at the second traffic light"]
NEG = ["what a breathtaking sunset over the sea",
       "i cannot stop laughing at this joke",
       "the music filled me with wonder",
       "she danced with wild delight"]
# (an arbitrary 'neutral/factual' vs 'expressive' concept -- NOT our valence set)

TMP_JSON = os.path.join(HERE, "_tmp_stimuli.json")
TMP_CSV_TL = os.path.join(HERE, "_tmp_stimuli_textlabel.csv")


def make_files():
    json.dump({"pos": POS, "neg": NEG}, open(TMP_JSON, "w"))
    with open(TMP_CSV_TL, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["text", "label"])
        for t in POS: w.writerow([t, "pos"])
        for t in NEG: w.writerow([t, "neg"])


def main():
    make_files()
    try:
        pj, nj = load_stimuli(TMP_JSON)
        pt, nt = load_stimuli(TMP_CSV_TL)
        assert pj == POS and nj == NEG, "JSON stimuli did not round-trip"
        assert pt == POS and nt == NEG, "text,label CSV did not parse correctly"
        pc, nc = load_stimuli(os.path.join(REPO, "examples", "stimuli_example.csv"))
        assert len(pc) == len(nc) >= 5 and all(pc) and all(nc), "pos,neg CSV template failed to load"
        print("  [PASS] load_stimuli parses .json, text/label .csv, and pos/neg .csv")

        p = ConceptProbe("openai-community/gpt2").fit(pj, nj)   # USER concept, not built-in valence
        au = p.auroc()
        print(f"  custom-concept AUROC on gpt2: {au:.3f}")
        assert au >= 0.75, f"user-supplied stimuli did not separate (AUROC {au:.3f})"
        print("  [PASS] ConceptProbe fits a user-supplied concept on gpt2")
        print("\nALL BYO-STIMULI TESTS PASSED")
    finally:
        for f in (TMP_JSON, TMP_CSV_TL):
            if os.path.exists(f):
                os.remove(f)


if __name__ == "__main__":
    main()
