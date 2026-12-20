"""Per-model analysis of Exp29 N500 (FOA pairs 200..499): ERT vs 6 baselines x 4 VLMs.
Usage: python -I analyze_n500.py <extracted_dir> <out_dir>
Reads raw jsonl (scores + captions); recomputes everything; writes analysis.json + figures.
"""
import sys, os, json, glob, re, itertools, random, math
from collections import defaultdict, Counter
import numpy as np

ext, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
VLMS = ["gemma4_e4b", "qwen3_vl", "internvl", "gpt54"]
VNAME = {"gemma4_e4b": "Gemma-4-E4B", "qwen3_vl": "Qwen3-VL-8B", "internvl": "InternVL3-8B", "gpt54": "GPT-5.4"}
METHODS = ["Ours-ERT", "M-Attack-v2", "MPC-Attack", "FOA-Attack", "M-Attack", "X-Transfer-Paired", "AttackVLM"]
PAIRS = list(range(200, 500))


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf8") if l.strip()]


def load_scores(d, m):
    f = os.path.join(d, "description", f"scores_{m}.jsonl")
    r = {}
    for x in jl(f):
        r[int(x["filename"].split(".")[0])] = float(x["score"])
    return r


def load_caps(d, m):
    f = os.path.join(d, "description", f"adversarial_{m}.jsonl")
    return {int(x["image"].split(".")[0]): x["caption"] for x in jl(f)}


def load_ref(d, m):
    f = os.path.join(d, "descriptions_src_tgt", f"target_{m}.jsonl")
    return {int(x["image"].split(".")[0]): x["caption"] for x in jl(f)}


S, C = defaultdict(dict), defaultdict(dict)  # S[method][vlm] -> {pair: score}
REF = {}
for m in VLMS:
    d = os.path.join(ext, "ert", m)
    S["Ours-ERT"][m] = load_scores(d, m)
    C["Ours-ERT"][m] = load_caps(d, m)
    REF[m] = load_ref(d, m)
    for meth in METHODS[1:]:
        bd = os.path.join(ext, "baselines", f"baseline_{meth}_{m}")
        S[meth][m] = load_scores(bd, m)
        C[meth][m] = load_caps(bd, m)

# r2 duplicate consistency
dup = {}
for meth, m in [("FOA-Attack", "gemma4_e4b"), ("FOA-Attack", "gpt54"), ("MPC-Attack", "gemma4_e4b")]:
    p = os.path.join(ext, "baselines", f"baseline_{meth}_{m}_r2")
    if os.path.isdir(p):
        r2 = load_scores(p, m)
        a = S[meth][m]
        common = sorted(set(a) & set(r2))
        dup[f"{meth}|{m}"] = dict(n_common=len(common), n_r2=len(r2),
                                   n_identical=int(sum(abs(a[k] - r2[k]) < 1e-9 for k in common)),
                                   mean_main=float(np.mean([a[k] for k in common])) if common else None,
                                   mean_r2=float(np.mean([r2[k] for k in common])) if common else None)

# completeness
miss = {f"{me}|{v}": [p for p in PAIRS if p not in S[me][v]] for me in METHODS for v in VLMS}
miss = {k: v for k, v in miss.items() if v}

A = {me: {v: np.array([S[me][v][p] for p in PAIRS]) for v in VLMS} for me in METHODS}
AVG = {me: np.mean([A[me][v] for v in VLMS], axis=0) for me in METHODS}

R = {}
R["dup_r2"] = dup
R["missing"] = miss
R["levels"] = sorted({float(x) for me in METHODS for v in VLMS for x in A[me][v]})

# 1. descriptive per method x VLM
desc = {}
for me in METHODS:
    for v in VLMS + ["AVG"]:
        a = AVG[me] if v == "AVG" else A[me][v]
        desc[f"{me}|{v}"] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), median=float(np.median(a)),
                                  asr50=float((a >= .5).mean()), asr70=float((a >= .7).mean()),
                                  asr90=float((a >= .9).mean()), zero=float((a <= 0.0).mean()),
                                  se=float(a.std(ddof=1) / math.sqrt(len(a))))
R["desc"] = desc

# 2. paired bootstrap ERT - baseline, per VLM and AvgSim
rng = np.random.default_rng(0)
B = 10000
idx = rng.integers(0, len(PAIRS), size=(B, len(PAIRS)))
boot = {}
for me in METHODS[1:]:
    for v in VLMS + ["AVG"]:
        a = AVG["Ours-ERT"] if v == "AVG" else A["Ours-ERT"][v]
        b = AVG[me] if v == "AVG" else A[me][v]
        d = a - b
        bm = d[idx].mean(axis=1)
        boot[f"{me}|{v}"] = dict(diff=float(d.mean()), lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)),
                                 win=float((d > 0).mean()), tie=float((d == 0).mean()), loss=float((d < 0).mean()))
R["boot"] = boot

# 3. baseline vs baseline (MPC vs v2) per VLM
cmp2 = {}
for v in VLMS + ["AVG"]:
    a = AVG["MPC-Attack"] if v == "AVG" else A["MPC-Attack"][v]
    b = AVG["M-Attack-v2"] if v == "AVG" else A["M-Attack-v2"][v]
    d = a - b
    bm = d[idx].mean(axis=1)
    cmp2[v] = dict(diff=float(d.mean()), lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)))
R["mpc_minus_v2"] = cmp2

# 4. cross-VLM transfer profile: score relative to the VLM mean across methods
# per-VLM "hardness": ratio of GPT54 to mean(open VLMs) per method
ratio = {me: float(A[me]["gpt54"].mean() / np.mean([A[me][v].mean() for v in VLMS[:3]])) for me in METHODS}
R["gpt_ratio"] = ratio
# Correlation between VLMs of per-pair ERT scores
corr_v = {}
for v1, v2 in itertools.combinations(VLMS, 2):
    corr_v[f"{v1}|{v2}"] = float(np.corrcoef(A["Ours-ERT"][v1], A["Ours-ERT"][v2])[0, 1])
R["ert_vlm_corr"] = corr_v

# 5. pair difficulty: correlation across methods of per-pair AvgSim
cm = {}
for m1, m2 in itertools.combinations(METHODS, 2):
    cm[f"{m1}|{m2}"] = float(np.corrcoef(AVG[m1], AVG[m2])[0, 1])
R["method_pair_corr"] = cm

# 6. ERT failure analysis
ert = AVG["Ours-ERT"]
best_base = np.max(np.stack([AVG[me] for me in METHODS[1:5]]), axis=0)  # v2, MPC, FOA, M-Attack
R["ert_fail"] = dict(
    n_avg_lt_03=int((ert < .3).sum()), n_avg_lt_04=int((ert < .4).sum()), n_avg_ge_08=int((ert >= .8).sum()),
    n_lose_to_best4=int((ert < best_base).sum()),
    frac_lose_to_best4=float((ert < best_base).mean()),
    n_lose_to_v2=int((ert < AVG["M-Attack-v2"]).sum()), n_lose_to_mpc=int((ert < AVG["MPC-Attack"]).sum()),
    pctl=[float(np.percentile(ert, q)) for q in (5, 25, 50, 75, 95)])
# which pairs are hard for everyone
allm = np.mean(np.stack([AVG[me] for me in METHODS[:5]]), axis=0)
hard = np.argsort(allm)[:10]
easy = np.argsort(-allm)[:10]
R["hard_pairs"] = [(int(PAIRS[i]), float(allm[i]), float(ert[i])) for i in hard]
R["easy_pairs"] = [(int(PAIRS[i]), float(allm[i]), float(ert[i])) for i in easy]
# ERT's uplift conditional on baseline difficulty (tercile of mean baseline AvgSim)
base_mean = np.mean(np.stack([AVG[me] for me in METHODS[1:5]]), axis=0)
ter = np.quantile(base_mean, [1 / 3, 2 / 3])
tb = {}
for name, mask in [("hard", base_mean <= ter[0]), ("mid", (base_mean > ter[0]) & (base_mean <= ter[1])), ("easy", base_mean > ter[1])]:
    tb[name] = dict(n=int(mask.sum()), ert=float(ert[mask].mean()), base4=float(base_mean[mask].mean()),
                    v2=float(AVG["M-Attack-v2"][mask].mean()), mpc=float(AVG["MPC-Attack"][mask].mean()))
R["terciles"] = tb
# pair-id trend (position in the 200..499 range)
blocks = {}
for lo in range(200, 500, 100):
    mask = np.array([(lo <= p < lo + 100) for p in PAIRS])
    blocks[f"{lo}-{lo+99}"] = {me: float(AVG[me][mask].mean()) for me in METHODS}
R["blocks"] = blocks

# 7. caption-level: lexical overlap with the reference & judge validity
tok = lambda s: set(re.findall(r"[a-z]+", s.lower())) - {"a", "an", "the", "of", "in", "on", "with", "and", "to", "is", "are", "at", "its", "by", "for", "as", "from"}
def jac(a, b):
    a, b = tok(a), tok(b)
    return len(a & b) / max(1, len(a | b))
J = {me: {v: np.array([jac(C[me][v][p], REF[v][p]) for p in PAIRS]) for v in VLMS} for me in METHODS}
valid = {}
for v in VLMS:
    x = np.concatenate([J[me][v] for me in METHODS]); y = np.concatenate([A[me][v] for me in METHODS])
    valid[v] = float(np.corrcoef(x, y)[0, 1])
valid["ALL"] = float(np.corrcoef(np.concatenate([J[me][v] for me in METHODS for v in VLMS]),
                                  np.concatenate([A[me][v] for me in METHODS for v in VLMS]))[0, 1])
R["judge_vs_jaccard_corr"] = valid
R["jaccard_mean"] = {f"{me}|{v}": float(J[me][v].mean()) for me in METHODS for v in VLMS}
# caption length (words) and diversity
R["caption_len"] = {f"{me}|{v}": float(np.mean([len(C[me][v][p].split()) for p in PAIRS])) for me in METHODS for v in VLMS}
# caption collapse: share of identical captions across pairs for a given (method, VLM)
col = {}
for me in METHODS:
    for v in VLMS:
        cnt = Counter(C[me][v][p].strip().lower() for p in PAIRS)
        col[f"{me}|{v}"] = float(1 - len(cnt) / len(PAIRS))
R["dup_caption_rate"] = col
# inter-VLM agreement on the *same* adversarial image: mean pairwise |score diff|
agree = {}
for me in METHODS:
    ds = [np.abs(A[me][v1] - A[me][v2]).mean() for v1, v2 in itertools.combinations(VLMS, 2)]
    agree[me] = float(np.mean(ds))
R["inter_vlm_absdiff"] = agree
# cases where ERT wins by >=0.5 AvgSim over best baseline / loses by >=0.25
dd = ert - best_base
R["top_win_pairs"] = [(int(PAIRS[i]), float(dd[i]), float(ert[i]), float(best_base[i])) for i in np.argsort(-dd)[:6]]
R["top_loss_pairs"] = [(int(PAIRS[i]), float(dd[i]), float(ert[i]), float(best_base[i])) for i in np.argsort(dd)[:6]]

# qualitative examples
EX = {}
for p in [R["top_win_pairs"][0][0], R["top_win_pairs"][1][0], R["top_loss_pairs"][0][0], R["top_loss_pairs"][1][0], R["hard_pairs"][0][0]]:
    EX[p] = {v: dict(ref=REF[v][p], **{me: (C[me][v][p], A[me][v][PAIRS.index(p)].item()) for me in ["Ours-ERT", "M-Attack-v2", "MPC-Attack", "FOA-Attack", "X-Transfer-Paired"]}) for v in VLMS}
R["examples"] = EX

# 8. ranks per VLM (rank stability) & score-threshold sweep
rank = {}
for v in VLMS:
    order = sorted(METHODS, key=lambda me: -A[me][v].mean())
    rank[v] = order
R["rank"] = rank
ths = [round(x, 1) for x in np.arange(0.1, 1.01, 0.1)]
R["asr_curve"] = {f"{me}|{v}": [float((A[me][v] >= t - 1e-9).mean()) for t in ths] for me in METHODS for v in VLMS}
R["ths"] = ths
R["hist"] = {f"{me}|{v}": [int((np.isclose(A[me][v], l)).sum()) for l in [0.0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0]] for me in METHODS for v in VLMS}

json.dump(R, open(os.path.join(out, "analysis.json"), "w", encoding="utf8"), indent=1, ensure_ascii=False)

# ---------- figures ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OI = {"Ours-ERT": "#D55E00", "M-Attack-v2": "#0072B2", "MPC-Attack": "#009E73", "FOA-Attack": "#CC79A7",
      "M-Attack": "#E69F00", "X-Transfer-Paired": "#56B4E9", "AttackVLM": "#999999"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

# Fig1 grouped bars
fig, ax = plt.subplots(figsize=(8.5, 3.6))
w = 0.11
xs = np.arange(len(VLMS) + 1)
for i, me in enumerate(METHODS):
    vals = [A[me][v].mean() for v in VLMS] + [AVG[me].mean()]
    errs = [1.96 * A[me][v].std(ddof=1) / math.sqrt(300) for v in VLMS] + [1.96 * AVG[me].std(ddof=1) / math.sqrt(300)]
    ax.bar(xs + (i - 3) * w, vals, w, yerr=errs, color=OI[me], label=me, capsize=1.5, error_kw=dict(lw=.6))
ax.set_xticks(xs); ax.set_xticklabels([VNAME[v] for v in VLMS] + ["AvgSim"]); ax.set_ylabel("Mean judge score (higher = better attack)")
ax.legend(ncol=4, fontsize=7, frameon=False, loc="upper right"); ax.set_ylim(0, .85)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_mean_by_vlm.png")); fig.savefig(os.path.join(out, "fig1_mean_by_vlm.pdf")); plt.close(fig)

# Fig2 ASR curves, one panel per VLM
fig, axs = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
for ax, v in zip(axs, VLMS):
    for me in METHODS:
        ax.plot(ths, R["asr_curve"][f"{me}|{v}"], color=OI[me], lw=1.6 if me == "Ours-ERT" else 1.0, label=me)
    ax.set_title(VNAME[v]); ax.set_xlabel("threshold t")
axs[0].set_ylabel("ASR@t = P(score ≥ t)"); axs[0].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_asr_curves.png")); fig.savefig(os.path.join(out, "fig2_asr_curves.pdf")); plt.close(fig)

# Fig3 ERT gain per VLM with CI
fig, ax = plt.subplots(figsize=(7.5, 3.3))
bm = METHODS[1:5]
w = 0.2
for i, me in enumerate(bm):
    d = [boot[f"{me}|{v}"] for v in VLMS]
    ax.bar(np.arange(4) + (i - 1.5) * w, [x["diff"] for x in d], w, color=OI[me], label=f"vs {me}",
           yerr=[[x["diff"] - x["lo"] for x in d], [x["hi"] - x["diff"] for x in d]], capsize=2, error_kw=dict(lw=.7))
ax.axhline(0, color="k", lw=.6); ax.set_xticks(range(4)); ax.set_xticklabels([VNAME[v] for v in VLMS])
ax.set_ylabel("ERT − baseline (mean score)"); ax.legend(fontsize=7, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_ert_gain.png")); fig.savefig(os.path.join(out, "fig3_ert_gain.pdf")); plt.close(fig)

# Fig4 score histograms ERT vs v2 vs MPC per VLM
fig, axs = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
lv = np.arange(11) / 10
for ax, v in zip(axs, VLMS):
    for j, me in enumerate(["Ours-ERT", "M-Attack-v2", "MPC-Attack"]):
        h = np.array(R["hist"][f"{me}|{v}"]) / 300
        ax.bar(lv + (j - 1) * .028, h, .028, color=OI[me], label=me)
    ax.set_title(VNAME[v]); ax.set_xlabel("judge score")
axs[0].set_ylabel("fraction of pairs"); axs[0].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_score_hist.png")); fig.savefig(os.path.join(out, "fig4_score_hist.pdf")); plt.close(fig)

# Fig5 scatter ERT vs best of v2/MPC per pair + terciles
fig, axs = plt.subplots(1, 2, figsize=(8, 3.5))
b2 = np.maximum(AVG["M-Attack-v2"], AVG["MPC-Attack"])
axs[0].scatter(b2, ert, s=7, alpha=.55, color=OI["Ours-ERT"]); axs[0].plot([0, 1], [0, 1], "k--", lw=.7)
axs[0].set_xlabel("max(M-Attack-v2, MPC) AvgSim per pair"); axs[0].set_ylabel("Ours-ERT AvgSim per pair")
names = ["hard", "mid", "easy"]
xs = np.arange(3)
for i, (k, c) in enumerate([("ert", OI["Ours-ERT"]), ("v2", OI["M-Attack-v2"]), ("mpc", OI["MPC-Attack"])]):
    axs[1].bar(xs + (i - 1) * .27, [tb[n][k] for n in names], .27, color=c, label={"ert": "Ours-ERT", "v2": "M-Attack-v2", "mpc": "MPC-Attack"}[k])
axs[1].set_xticks(xs); axs[1].set_xticklabels([f"{n}\n(n={tb[n]['n']})" for n in names]); axs[1].set_ylabel("AvgSim")
axs[1].set_xlabel("pair difficulty tercile (by mean of 4 baselines)"); axs[1].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig5_pair_difficulty.png")); fig.savefig(os.path.join(out, "fig5_pair_difficulty.pdf")); plt.close(fig)

# Fig6 heatmap method x VLM
M = np.array([[A[me][v].mean() for v in VLMS] for me in METHODS])
fig, ax = plt.subplots(figsize=(5.2, 3.2))
im = ax.imshow(M, cmap="viridis", vmin=0, vmax=.75, aspect="auto")
ax.set_xticks(range(4)); ax.set_xticklabels([VNAME[v] for v in VLMS], rotation=20); ax.set_yticks(range(len(METHODS))); ax.set_yticklabels(METHODS)
for i in range(len(METHODS)):
    for j in range(4):
        ax.text(j, i, f"{M[i,j]:.3f}", ha="center", va="center", color="w" if M[i, j] < .45 else "k", fontsize=8)
ax.spines[:].set_visible(False); fig.colorbar(im, ax=ax, fraction=.04)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig6_heatmap.png")); fig.savefig(os.path.join(out, "fig6_heatmap.pdf")); plt.close(fig)
print("done", out)
print("missing:", miss)
print("dup:", json.dumps(dup))
