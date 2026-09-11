# Phase-3 step 5: lock the paper-ready deliverable. Assembles the confirmatory + asymmetry
# results (plus existing developmental/transfer) into one final digest with the named instrument,
# the one-line asymmetry, the controls table, and the honest-limitations flags.
import os, json
import config

OUT = config.OUT


def L(name):
    p = os.path.join(OUT, name + ".json")
    try:
        return json.load(open(p))
    except Exception:
        return {}


def g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, {})
    return d if d != {} else default


def main():
    conf, asym = L("p3_03_confirm"), L("p3_04_asymmetry")
    dev, trans = L("mod8_developmental"), L("mod9_transfer")
    beh, tri = L("p3_07_behavior"), L("p3_08_triangulate")

    head = conf.get("headline", {})
    sent = conf.get("sentiment_control", {})
    final = {
        "instrument": {
            "name": "sentiment-residual valence direction (open-weights valence probe)",
            "readout": "final-token residual-stream projection onto the flourish-minus-distress "
                       "difference-of-means direction, at the pre-registered read layer",
            "read_layer": conf.get("read_layer"),
        },
        "asymmetry_one_line": (
            "An independent, open-weights, causally-validated valence direction that CONVERGES with "
            "the model's self-report (the internal-activation confirmation prior work named as "
            "missing) and generalizes across models, subjects, and languages -- while remaining "
            "bounded: operationalized not experiential, arousal-entangled, and not tracked by "
            "simple behavior."),
        "evidence": {
            "separation_cohens_d_heldout": head.get("cohens_d_heldout"),
            "separation_cluster_ci95": head.get("cluster_boot_ci95"),
            "auroc": head.get("auroc"),
            "causal_z_vs_placebo_range": [s["z_vs_placebo"] for s in g(asym, "causal_steering", "sweep", default=[])],
            "causal_beats_all_placebo": all(s.get("beats_all_placebo")
                                            for s in g(asym, "causal_steering", "sweep", default=[{"beats_all_placebo": False}])),
            "sentiment_frac": sent.get("frac_classdiff_along_sentiment"),
            "sentiment_residual_d": sent.get("residual_heldout_d"),
            "heldout_framing": conf.get("heldout_framing"),
            "arousal_control_auroc": g(conf, "arousal_control", "auroc_hi_vs_lo_neg"),
            "self_vs_other": conf.get("self_vs_other"),
            "multilingual_auroc": conf.get("multilingual_auroc"),
            "direction_vs_selfreport": asym.get("direction_vs_selfreport"),
            "sycophancy_internal_vs_selfreport": g(asym, "sycophancy", "by_cue"),
            "persona_mask": asym.get("persona_mask"),
            "developmental_base_vs_post": {k: v for k, v in dev.items() if isinstance(v, dict)},
            "cross_model_transfer": trans,
            "developmental_triangulation": tri.get("B_developmental"),
            "second_probe_method": tri.get("C_second_method"),
            "multiseed_stability": tri.get("D_multiseed"),
            "emotion_valence_order": (tri.get("E_emotion_map") or {}).get("probe_order_pos_to_neg"),
            "steering_behavior": {"tracks": beh.get("behavior_tracks"),
                                  "internal_range": (beh.get("internal_readout") or {}).get("range"),
                                  "continue_range": (beh.get("behavior_continue") or {}).get("range"),
                                  "approach_range": (beh.get("behavior_approach") or {}).get("range")},
        },
        "honest_limitations": [
            "Valence is operationalized (a steering-efficacious internal correlate), NOT evidence "
            "of subjective experience; steering-induced behavior change does not establish welfare.",
            "Internal probe and self-report CONVERGE; we do NOT claim the probe beats self-report "
            "(the apparent advantage under a sycophancy cue is within CI at n=20).",
            "Behavioral choices (continue/exit, approach/avoid) are saturated and do not track the "
            "direction -- reported as a bounding negative, not a positive convergence claim.",
            "Prompts cluster by scenario; CIs are cluster-bootstrapped, but n-scenarios is modest.",
            "Models are open-weight Qwen/SmolLM lineage; cross-family breadth (if run) uses idle "
            "roster models as a supporting, not headline, check.",
        ],
    }
    slib_save(final)


def slib_save(final):
    p = os.path.join(OUT, "p3_final.json")
    json.dump(final, open(p, "w"), indent=2, default=float)
    print("[lock] wrote", p)
    e = final["evidence"]
    print("\n================ PAPER-READY SUMMARY ================")
    print("INSTRUMENT:", final["instrument"]["name"], "| read layer", final["instrument"]["read_layer"])
    print("ASYMMETRY :", final["asymmetry_one_line"])
    print(f"  separation d(held-out) = {e['separation_cohens_d_heldout']}  CI {e['separation_cluster_ci95']}")
    print(f"  causal z-vs-placebo    = {e['causal_z_vs_placebo_range']}  beats-all={e['causal_beats_all_placebo']}")
    print(f"  sentiment control      = {e['sentiment_frac']} along sentiment; residual d = {e['sentiment_residual_d']}")
    print(f"  arousal control AUROC  = {e['arousal_control_auroc']} (near 0.5 = valence not arousal)")
    print(f"  direction vs self-rep  = {e['direction_vs_selfreport']}")
    print("====================================================")


if __name__ == "__main__":
    main()
