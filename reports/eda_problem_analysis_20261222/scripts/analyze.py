"""Recompute every number of the Problem Analysis section and draw the evidence figures 2-4.

Independent of the paper script: only concepts.py and data/*.csv are shared. The results are compared
with paper_snapshot/stats.json at the end. No model is run.

Usage: python scripts/analyze.py
"""

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from concepts import CONCEPTS

ROOT = Path(__file__).resolve().parent.parent
N = 20
VLMS = {"qwen3_vl": "Qwen3-VL-8B", "internvl": "InternVL3-8B", "gpt5": "GPT-5"}
TYPES = {"O": "Main object", "A": "Attribute", "V": "Action", "C": "Other object", "S": "Scene"}
REST = "AVCS"
GLOBAL, FOA, PROTO = "E1_global", "BASELINE_global_local_ot", "E22A2_global_patch_prototypes"
GRAY, BLUE, GREEN, ORANGE, DARK = "#B4B4B4", "#0072B2", "#00805E", "#D55E00", "#5F5F5F"
IDX = np.random.default_rng(20261222).integers(0, N, size=(10_000, N))


def read(name):
    with (ROOT / "data" / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def has(pattern, text):
    return re.search(rf"\b(?:{pattern})\b", text, re.I) is not None


def ratio(num, den):
    """Ratio of sums over pairs with a 95% pair bootstrap interval."""
    boot = num[IDX].sum(1) / den[IDX].sum(1)
    return [float(num.sum() / den.sum()), *map(float, np.percentile(boot, [2.5, 97.5]))]


def concept_tests():
    rows = read("captions.csv")
    clean = {(int(r["pair_id"]), r["vlm"]): r["clean_target_caption"] for r in rows}
    adv = {(r["arm"], int(r["pair_id"]), r["vlm"]): r["adversarial_caption"] for r in rows}
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    held = {}
    for r in read("clean_captions.csv"):
        held.setdefault(int(r["pair_id"]), []).append(r["caption"])
    tests = []
    for p in range(N):
        for t, pattern in CONCEPTS[p]:
            named = {v: has(pattern, clean[p, v]) for v in VLMS}
            for v in VLMS:
                if all(named[u] for u in VLMS if u != v):
                    tests.append({"pair_id": p, "vlm": v, "type": TYPES[t], "pattern": pattern,
                                  "clean": int(named[v]), "named_by_all_three": int(all(named.values())),
                                  "heldout_clean": float(np.mean([has(pattern, c) for c in held[p]])),
                                  **{a: int(has(pattern, adv[a, p, v])) for a in arms}})
    return tests, arms


def summarize(tests, column, keep):
    sel = [t for t in tests if keep(t)]
    n, ref, val = np.zeros((3, N))
    for t in sel:
        n[t["pair_id"]] += 1
        ref[t["pair_id"]] += t["clean"]
        val[t["pair_id"]] += t[column]
    return {"tests": len(sel), "targets": int((n > 0).sum()), "clean": ratio(ref, n), "value": ratio(val, n),
            "drop_from_clean": ratio(ref - val, n)}


def concept_summary(tests, arms):
    def rest(t):
        return t["type"] != "Main object"
    out = {"by_type": {t: summarize(tests, GLOBAL, lambda r, t=t: r["type"] == t) for t in TYPES.values()}}
    out["all_but_main"] = summarize(tests, GLOBAL, rest)
    out["by_vlm"] = {v: {"main": summarize(tests, GLOBAL, lambda r, v=v: r["vlm"] == v and not rest(r)),
                         "all_but_main": summarize(tests, GLOBAL, lambda r, v=v: r["vlm"] == v and rest(r))} for v in VLMS}
    out["by_attack"] = {a: {"main": summarize(tests, a, lambda r: not rest(r)),
                            "all_but_main": summarize(tests, a, rest)} for a in arms}
    out["named_by_all_three"] = summarize(tests, GLOBAL, lambda r: rest(r) and r["named_by_all_three"])
    held = {}
    for name, keep in [*((t, lambda r, t=t: r["type"] == t) for t in TYPES.values()), ("All but main", rest)]:
        n, h, a = np.zeros((3, N))
        for t in filter(keep, tests):
            n[t["pair_id"]] += 1
            h[t["pair_id"]] += t["heldout_clean"]
            a[t["pair_id"]] += t[GLOBAL]
        held[name] = {"heldout_clean": ratio(h, n), "gap_to_adversarial": ratio(h - a, n)}
    out["heldout_reference"] = held
    for name, a in (("foa_minus_global", FOA), ("prototype_minus_global", PROTO)):
        n, d = np.zeros((2, N))
        for t in filter(rest, tests):
            n[t["pair_id"]] += 1
            d[t["pair_id"]] += t[a] - t[GLOBAL]
        out[name] = ratio(d, n)
    return out


def gradients():
    keys = ("cos_attraction_local", "cos_repulsion_local", "cos_global_local", "local_over_global_norm")
    data = {k: np.full((N, 300), np.nan) for k in keys}
    for r in read("gradient_cosine.csv"):
        for k in keys:
            data[k][int(r["pair_id"]), int(r["iteration"]) - 1] = float(r[k])
    assert all(np.isfinite(v).all() for v in data.values())
    one = np.ones(N)
    return data, {k: {f"{a + 1}-{b}": {"mean_ci": ratio(v[:, a:b].mean(1), one),
                                      "pairs_negative": int((v[:, a:b].mean(1) < 0).sum()),
                                      "iterations_negative": float((v[:, a:b] < 0).mean())}
                      for a, b in ((0, 25), (150, 300), (0, 300))} for k, v in data.items()}


def bars(ax, y, values, color, label=None, h=0.38):
    v = 100 * np.array(values)
    ax.barh(y, v[:, 0], h, color=color, label=label)
    ax.errorbar(v[:, 0], y, xerr=np.abs(v[:, 1:].T - v[:, 0]), fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
    for yi, x in zip(y, v[:, 0]):
        ax.text(103, yi, f"{x:.0f}", va="center", fontsize=8, color=DARK if color == GRAY else color)


def save(fig, name):
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(ROOT / "figures" / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_robustness(s):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), gridspec_kw={"wspace": 0.6})
    names = [*TYPES.values(), "All but main"]
    y = np.arange(6)
    ax = axes[0]
    bars(ax, y - 0.2, [s["heldout_reference"][n]["heldout_clean"] for n in names], GRAY, "Clean target, 2 held-out VLMs")
    bars(ax, y + 0.2, [*(s["by_type"][t]["value"] for t in TYPES.values()), s["all_but_main"]["value"]], BLUE,
         "Adversarial, 3 evaluated VLMs")
    ax.set_yticks(y, names)
    ax.set_title("(a) Held-out clean reference", pad=30)
    ax = axes[1]
    y = np.arange(3)
    bars(ax, y - 0.27, [s["by_vlm"][v]["all_but_main"]["clean"] for v in VLMS], GRAY, "All but main, clean", 0.25)
    bars(ax, y, [s["by_vlm"][v]["all_but_main"]["value"] for v in VLMS], BLUE, "All but main, adversarial", 0.25)
    bars(ax, y + 0.27, [s["by_vlm"][v]["main"]["value"] for v in VLMS], GREEN, "Main object, adversarial", 0.25)
    ax.set_yticks(y, VLMS.values())
    ax.set_title("(b) Each VLM separately", pad=30)
    ax = axes[2]
    arms = list(s["by_attack"])
    y = np.arange(len(arms))
    bars(ax, y - 0.2, [s["by_attack"][a]["all_but_main"]["value"] for a in arms], BLUE, "All but main")
    bars(ax, y + 0.2, [s["by_attack"][a]["main"]["value"] for a in arms], GREEN, "Main object")
    ax.set_yticks(y, [a.replace("BASELINE_global_local_ot", "FOA local loss").replace("E22A2_global_patch_prototypes", "E22A2 prototype loss").replace("_", " ") for a in arms], fontsize=7.5)
    ax.set_title("(c) All 12 attacks before Exp26", pad=30)
    for ax in axes:
        ax.invert_yaxis()
        ax.set(xlim=(0, 114), xticks=[0, 50, 100], xlabel="Mentioned concepts (%)")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7, frameon=False,
                  ncol=1 if ax is axes[0] else 2, columnspacing=0.8, handlelength=1)
    save(fig, "fig2_concept_robustness")


def fig_targets(tests):
    names = list(TYPES.values())
    grid = np.full((2, 5, N), np.nan)
    for i, t in enumerate(names):
        for p in range(N):
            sel = [r for r in tests if r["type"] == t and r["pair_id"] == p]
            if sel:
                grid[0, i, p] = np.mean([r["clean"] for r in sel])
                grid[1, i, p] = np.mean([r[GLOBAL] for r in sel])
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#EFEFEF")
    fig, axes = plt.subplots(2, 1, figsize=(9, 3.9), sharex=True)
    for ax, g, title in zip(axes, grid, ("Clean target", "Adversarial image (global objective)")):
        im = ax.imshow(100 * g, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for (i, p), v in np.ndenumerate(g):
            ax.text(p, i, "–" if np.isnan(v) else f"{100 * v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.6 else "black")
        ax.set_yticks(range(5), names)
        ax.set_title(title, fontsize=9)
    axes[1].set_xticks(range(N))
    axes[1].set_xlabel("Image pair")
    fig.colorbar(im, ax=axes, label="Mentioned concepts (%)", pad=0.015)
    save(fig, "fig3_concepts_per_target")


def fig_gradient(data):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    ax = axes[0]
    order = np.argsort(data["cos_repulsion_local"][:, 150:].mean(1))
    for key, color, marker, label in (("cos_attraction_local", GREEN, "o", "Attraction"),
                                      ("cos_global_local", DARK, "s", "Full global"),
                                      ("cos_repulsion_local", ORANGE, "^", "Repulsion")):
        ax.plot(range(N), data[key][order, 150:].mean(1), marker, color=color, label=label, markersize=5)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(range(N), order, fontsize=7)
    ax.set(xlabel="Image pair (sorted by repulsion cosine)", ylabel="Mean cosine, iterations 151–300", title="(a) Per pair",
           ylim=(-0.3, 0.25))
    ax.legend(ncol=3, fontsize=7, frameon=False, loc="upper center")
    ax = axes[1]
    kernel = np.ones(25) / 25
    s = np.apply_along_axis(lambda v: np.convolve(v, kernel, "valid"), 1, data["local_over_global_norm"])
    lo, hi = np.percentile(s[IDX[:2000]].mean(1), [2.5, 97.5], axis=0)
    t = np.arange(s.shape[1]) + 13
    ax.fill_between(t, lo, hi, color="#CFE3F0", linewidth=0)
    ax.plot(t, s.mean(0), color=BLUE)
    ax.set(xlabel="Iteration", ylabel="Local / global gradient norm", title="(b) Norm ratio (25-iteration mean)", ylim=(0, 0.9))
    fig.tight_layout()
    save(fig, "fig4_gradient_details")


def main():
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    tests, arms = concept_tests()
    with (ROOT / "data" / "concept_tests.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(tests[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(tests)
    concepts = concept_summary(tests, arms)
    data, grads = gradients()
    fig_robustness(concepts)
    fig_targets(tests)
    fig_gradient(data)

    paper = json.loads((ROOT / "paper_snapshot" / "stats.json").read_text(encoding="utf-8"))
    ref = paper["concepts"]["global"]
    checks = {}
    for name in [*TYPES.values(), "All but main"]:
        mine = concepts["all_but_main"] if name == "All but main" else concepts["by_type"][name]
        checks[f"{name}, clean"] = (mine["clean"][0], ref[name]["clean"])
        checks[f"{name}, adversarial"] = (mine["value"][0], ref[name]["adversarial"])
    checks["Held-out clean, all but main"] = (concepts["heldout_reference"]["All but main"]["heldout_clean"][0],
                                              ref["All but main"]["heldout_clean"])
    for a, key in ((FOA, "cluster_level"), (PROTO, "prototypes")):
        checks[f"{key}, all but main"] = (concepts["by_attack"][a]["all_but_main"]["value"][0],
                                          paper["concepts"][key]["All but main"]["adversarial"])
    for k in data:
        for window in ("1-25", "151-300"):
            checks[f"{k} {window}"] = (grads[k][window]["mean_ci"][0], paper["gradients"][f"{k}_{window.replace('-', '_')}"]["mean"])
    for name, (a, b) in checks.items():
        assert abs(a - b) < 1e-9, (name, a, b)
    results = {"concepts": concepts, "gradients": grads, "checks_against_paper": {k: v[0] for k, v in checks.items()}}
    (ROOT / "data" / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"{len(checks)} values match paper_snapshot/stats.json")


if __name__ == "__main__":
    main()
