"""Statistics and two-panel figure of the Problem Analysis section.

(a) Object bias: share of target concepts that each VLM mentions on the clean target and on the
    adversarial image of the global attack, by concept type.
(b) Gradient conflict: cosine between the local alignment gradient and the attraction, repulsion,
    and full global gradients over the 300 iterations of one global + local attack (20 pairs).

A concept is tested for one VLM only when both other VLMs mention it on the clean target, and the
same VLM captions the clean target and the adversarial image. Intervals resample the image pairs.

Input: ../problem_analysis/analysis/{concepts.py, data/*.csv} (see extract_data.py). No model is run.
"""

import csv
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGURES = Path(__file__).resolve().parent
ANALYSIS = FIGURES.parent / "problem_analysis" / "analysis"
DATA = ANALYSIS / "data"
sys.path.insert(0, str(ANALYSIS))
from concepts import CONCEPTS  # noqa: E402

N_PAIRS, N_ITER, WINDOW, N_BOOT = 20, 300, 25, 10_000
VLMS = ("qwen3_vl", "internvl", "gpt5")
TYPES = {"O": "Main object", "A": "Attribute", "V": "Action", "C": "Other object", "S": "Scene"}
GLOBAL, CLUSTER, PROTOTYPE = "E1_global", "BASELINE_global_local_ot", "E22A2_global_patch_prototypes"
GRAY, BLUE, GREEN, ORANGE, DARK = "#B4B4B4", "#0072B2", "#00805E", "#D55E00", "#5F5F5F"
LIGHT = {GREEN: "#CCE8DF", ORANGE: "#F8DFCC", DARK: "#E6E6E6"}  # opaque band colors; no PDF transparency


def read(name):
    with (DATA / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def has(pattern, text):
    return re.search(rf"\b(?:{pattern})\b", text, re.I) is not None


def per_pair(pairs, values):
    pairs, values = np.asarray(pairs), np.asarray(values, float)
    return np.array([values[pairs == p].mean() for p in range(N_PAIRS)])


def bootstrap(values, idx):
    """95% interval of the mean when the image pairs (first axis) are resampled."""
    return np.percentile(values[idx].mean(axis=1), [2.5, 97.5], axis=0)


def concept_stats(idx):
    rows = read("captions.csv")
    clean = {(int(r["pair_id"]), r["vlm"]): r["clean_target_caption"] for r in rows}
    adv = {(r["arm"], int(r["pair_id"]), r["vlm"]): r["adversarial_caption"] for r in rows}
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    heldout = {}  # clean-target captions of two VLMs that were not used to build the concept lists
    for r in read("clean_captions.csv"):
        heldout.setdefault(int(r["pair_id"]), []).append(r["caption"])
    items = [(p, v, t, c) for p in range(N_PAIRS) for v in VLMS for t, c in CONCEPTS[p]
             if all(has(c, clean[p, u]) for u in VLMS if u != v)]

    def rates(types, attacks):
        n, kept_clean, kept_adv, kept_held = np.zeros((4, N_PAIRS))
        for p, v, t, c in items:
            if t in types:
                n[p] += 1
                kept_clean[p] += has(c, clean[p, v])
                kept_held[p] += np.mean([has(c, text) for text in heldout[p]])
                kept_adv[p] += np.mean([has(c, adv[a, p, v]) for a in attacks])
        total = n[idx].sum(axis=1)

        def ci(x):
            return np.percentile(x[idx].sum(axis=1) / total, [2.5, 97.5]).tolist()

        return {"tests": int(n.sum()), "targets": int((n > 0).sum()),
                "clean": kept_clean.sum() / n.sum(), "clean_ci": ci(kept_clean),
                "adversarial": kept_adv.sum() / n.sum(), "adversarial_ci": ci(kept_adv),
                "drop": (kept_clean - kept_adv).sum() / n.sum(), "drop_ci": ci(kept_clean - kept_adv),
                "heldout_clean": kept_held.sum() / n.sum(),
                "heldout_drop_ci": ci(kept_held - kept_adv)}

    groups = {**{name: t for t, name in TYPES.items()}, "All but main": "AVCS"}
    settings = {"global": [GLOBAL], "cluster_level": [CLUSTER], "prototypes": [PROTOTYPE], "all_12_attacks": arms}
    stats = {s: {g: rates(t, a) for g, t in groups.items()} for s, a in settings.items()}

    score = {a: per_pair([int(r["pair_id"]) for r in rows if r["arm"] == a],
                         [float(r["score"]) for r in rows if r["arm"] == a]) for a in arms}
    stats["score"] = {a: score[a].mean() for a in arms}
    for name, a in (("cluster_level", CLUSTER), ("prototypes", PROTOTYPE)):
        diff = score[a] - score[GLOBAL]
        stats[f"score_{name}_minus_global"] = [diff.mean(), *bootstrap(diff, idx)]
    return stats


def gradient_stats(idx):
    rows = read("gradient_cosine.csv")
    keys = ("cos_attraction_local", "cos_repulsion_local", "cos_global_local", "local_over_global_norm")
    data = {k: np.full((N_PAIRS, N_ITER), np.nan) for k in keys}
    for r in rows:
        for k in keys:
            data[k][int(r["pair_id"]), int(r["iteration"]) - 1] = float(r[k])
    stats = {}
    for k in keys:
        assert np.isfinite(data[k]).all()
        for a, b in ((0, 25), (150, 300), (0, 300)):
            v = data[k][:, a:b].mean(axis=1)
            stats[f"{k}_{a + 1}_{b}"] = {"mean": v.mean(), "ci": bootstrap(v, idx).tolist(),
                                         "negative_pairs": int((v < 0).sum()),
                                         "negative_iterations": float((data[k][:, a:b] < 0).mean())}
    return data, stats


def smooth(x):
    kernel = np.ones(WINDOW) / WINDOW
    return np.apply_along_axis(lambda v: np.convolve(v, kernel, "valid"), 1, x)


def main():
    idx = np.random.default_rng(20261222).integers(0, N_PAIRS, size=(N_BOOT, N_PAIRS))
    concepts = concept_stats(idx)
    grad, grad_stats = gradient_stats(idx)
    text = json.dumps({"concepts": concepts, "gradients": grad_stats}, indent=2, default=float)
    (ANALYSIS / "stats.json").write_text(text + "\n", encoding="utf-8")
    print(text)

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 1.9))

    # (a) Mentioned concepts by type
    names = [*TYPES.values(), "All but main"]
    y, h = np.array([0, 1, 2, 3, 4, 5.25]), 0.38
    for offset, key, color, label in ((-0.5, "clean", GRAY, "Clean target"), (0.5, "adversarial", BLUE, "Adversarial")):
        rows = [concepts["global"][name] for name in names]
        share = 100 * np.array([r[key] for r in rows])
        ci = 100 * np.array([r[f"{key}_ci"] for r in rows]).T
        ax1.barh(y + offset * h, share, h, color=color, label=label)
        ax1.errorbar(share, y + offset * h, xerr=np.abs(ci - share), fmt="none", ecolor="black",
                     elinewidth=0.6, capsize=1.2, capthick=0.6)
        for yi, v in zip(y + offset * h, share):
            ax1.text(103, yi, f"{v:.0f}", ha="left", va="center", fontsize=7, color=DARK if key == "clean" else BLUE)
    ax1.set(yticks=y, xlim=(0, 116), ylim=(5.8, -0.55), xticks=[0, 50, 100])
    ax1.set_yticklabels(names)
    ax1.axhline(4.625, color=GRAY, linewidth=0.5, linestyle=":")
    ax1.set_xlabel("Mentioned concepts (%)", x=50 / 116)
    ax1.tick_params(axis="y", length=0, pad=2)
    ax1.spines["bottom"].set_bounds(0, 100)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.38, 0.985), ncol=2, handlelength=0.8, handletextpad=0.35,
               columnspacing=0.8, borderaxespad=0.0)

    # (b) Cosine with the local gradient
    t = np.arange(N_ITER - WINDOW + 1) + (WINDOW + 1) / 2
    for key, color, style, label, pos in (
            ("cos_attraction_local", GREEN, "-", "Attraction", (175, 0.11)),
            ("cos_global_local", DARK, ":", "Global", (262, -0.095)),
            ("cos_repulsion_local", ORANGE, "--", "Repulsion", (175, -0.245))):
        s = smooth(grad[key])
        lo, hi = bootstrap(s, idx[:2000])
        ax2.fill_between(t, lo, hi, color=LIGHT[color], linewidth=0, zorder=0.9 if color == DARK else 1)
        ax2.plot(t, s.mean(axis=0), color=color, linestyle=style, linewidth=1.2, zorder=3)
        ax2.text(*pos, label, color=color, ha="center", va="center", fontsize=7.5)
    ax2.axhline(0, color="black", linewidth=0.6, zorder=2)
    ax2.set(xlim=(0, 300), ylim=(-0.28, 0.23), xticks=[0, 100, 200, 300], yticks=[-0.2, 0, 0.2], xlabel="Iteration")
    ax2.set_ylabel("Cosine similarity", labelpad=2)

    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.19, top=0.905, wspace=0.5)
    for x0, tag in ((0.0, "(a)"), (0.57, "(b)")):
        fig.text(x0, 0.995, tag, ha="left", va="top", fontsize=8.5)
    fig.savefig(FIGURES / "problem_analysis_v2.pdf")
    fig.savefig(FIGURES / "problem_analysis_v2.png", dpi=300)


if __name__ == "__main__":
    main()
