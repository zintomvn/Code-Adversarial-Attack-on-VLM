"""Pooled analysis of FOA pairs 0..499 (Exp31 0-199 + Exp29 200-499).
Usage: python analyze_500.py <exp31_per_pair_scores.csv> <exp29_extracted_dir> <out_dir>
"""
import sys, os, json, csv, math, itertools
import numpy as np

csv31, ext, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
VLMS = ["gemma4_e4b", "qwen3_vl", "internvl", "gpt54"]
VN = {"gemma4_e4b": "Gemma-4-E4B", "qwen3_vl": "Qwen3-VL-8B", "internvl": "InternVL3-8B", "gpt54": "GPT-5.4", "AVG": "AvgSim"}
METHODS = ["Ours-ERT", "M-Attack-v2", "MPC-Attack", "FOA-Attack", "M-Attack", "X-Transfer-Paired", "AttackVLM"]
P1, P2 = list(range(0, 200)), list(range(200, 500))
PAIRS = P1 + P2

def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf8") if l.strip()]

def sc(d, m):
    return {int(x["filename"].split(".")[0]): float(x["score"]) for x in jl(f"{d}/description/scores_{m}.jsonl")}

rows = {int(r["pair"]): r for r in csv.DictReader(open(csv31, encoding="utf8"))}
assert sorted(rows) == P1
A = {me: {} for me in METHODS}
for me in METHODS:
    for v in VLMS:
        a1 = np.array([float(rows[p][f"{me}|{v}"]) for p in P1])
        d = f"{ext}/ert/{v}" if me == "Ours-ERT" else f"{ext}/baselines/baseline_{me}_{v}"
        s = sc(d, v)
        a2 = np.array([s[p] for p in P2])
        A[me][v] = np.concatenate([a1, a2])
AVG = {me: np.mean([A[me][v] for v in VLMS], axis=0) for me in METHODS}
# consistency check with the Exp31 csv AvgSim column
chk = max(abs(float(rows[p]["Ours-ERT|AvgSim"]) - AVG["Ours-ERT"][i]) for i, p in enumerate(P1))
N = len(PAIRS)
R = {"n": N, "avgsim_csv_check_maxabs": chk}
rng = np.random.default_rng(0)
B = 10000
idx = rng.integers(0, N, size=(B, N))
i1 = rng.integers(0, 200, size=(B, 200)); i2 = rng.integers(0, 300, size=(B, 300))
sl1, sl2 = slice(0, 200), slice(200, 500)

def get(me, v):
    return AVG[me] if v == "AVG" else A[me][v]

R["desc"] = {}
for me in METHODS:
    for v in VLMS + ["AVG"]:
        a = get(me, v)
        R["desc"][f"{me}|{v}"] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), se=float(a.std(ddof=1) / math.sqrt(N)),
                                       median=float(np.median(a)), asr50=float((a >= .5).mean()), asr70=float((a >= .7).mean()),
                                       asr90=float((a >= .9).mean()), zero=float((a <= 0).mean()))
R["boot"] = {}
for me in METHODS[1:]:
    for v in VLMS + ["AVG"]:
        d = get("Ours-ERT", v) - get(me, v)
        bm = d[idx].mean(axis=1)
        R["boot"][f"{me}|{v}"] = dict(diff=float(d.mean()), lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)),
                                       win=float((d > 0).mean()), tie=float((d == 0).mean()), loss=float((d < 0).mean()))
# MPC - v2
R["mpc_v2"] = {}
for v in VLMS + ["AVG"]:
    d = get("MPC-Attack", v) - get("M-Attack-v2", v); bm = d[idx].mean(axis=1)
    R["mpc_v2"][v] = dict(diff=float(d.mean()), lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)))

# blocks: ERT gain by 100-pair block (AvgSim) and by VLM x cohort
blk = [(0, 100), (100, 200), (200, 300), (300, 400), (400, 500)]
R["blocks"] = {}
for lo, hi in blk:
    r = {}
    for me in METHODS[:5]:
        r[me] = float(AVG[me][lo:hi].mean())
    for me in ["M-Attack-v2", "MPC-Attack"]:
        d = (AVG["Ours-ERT"] - AVG[me])[lo:hi]
        bs = d[rng.integers(0, hi - lo, size=(B, hi - lo))].mean(axis=1)
        r["gain_" + me] = (float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    R["blocks"][f"{lo}-{hi-1}"] = r
# cohort (0-199 vs 200-499) heterogeneity of gain: difference-in-differences with independent resampling
R["did"] = {}
for me in ["M-Attack-v2", "MPC-Attack", "FOA-Attack", "M-Attack"]:
    for v in VLMS + ["AVG"]:
        d = get("Ours-ERT", v) - get(me, v)
        g1, g2 = d[sl1], d[sl2]
        bm = g2[i2].mean(axis=1) - g1[i1].mean(axis=1)
        R["did"][f"{me}|{v}"] = dict(g01=float(g1.mean()), g02=float(g2.mean()), did=float(g2.mean() - g1.mean()),
                                      lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)))
# three-way split dev(0-99)/mid(100-199)/heldout(200-499) gain vs v2, mpc
R["split3"] = {}
for name, (lo, hi) in {"0-99": (0, 100), "100-199": (100, 200), "200-499": (200, 500)}.items():
    r = {}
    for me in ["M-Attack-v2", "MPC-Attack"]:
        d = (AVG["Ours-ERT"] - AVG[me])[lo:hi]
        bs = d[rng.integers(0, hi - lo, size=(B, hi - lo))].mean(axis=1)
        r[me] = (float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    R["split3"][name] = r

# robust success: pair scored >= t on all four VLMs
R["all4"] = {}
for t in (0.5, 0.7):
    for me in METHODS[:6]:
        ok = np.all([A[me][v] >= t - 1e-9 for v in VLMS], axis=0)
        R["all4"][f"{me}|{t}"] = dict(rate=float(ok.mean()), n=int(ok.sum()),
                                       r01=float(ok[sl1].mean()), r02=float(ok[sl2].mean()))
    for me in ["M-Attack-v2", "MPC-Attack"]:
        e = np.all([A["Ours-ERT"][v] >= t - 1e-9 for v in VLMS], axis=0).astype(float)
        o = np.all([A[me][v] >= t - 1e-9 for v in VLMS], axis=0).astype(float)
        d = e - o; bm = d[idx].mean(axis=1)
        R["all4"][f"diff_{me}|{t}"] = dict(diff=float(d.mean()), lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)),
                                            e_only=int(((e == 1) & (o == 0)).sum()), o_only=int(((e == 0) & (o == 1)).sum()))
# any-VLM-fails: number of VLMs with score >= 0.5 distribution
R["nvlm_ge50"] = {me: [int((np.sum([A[me][v] >= .5 for v in VLMS], axis=0) == k).sum()) for k in range(5)] for me in METHODS[:6]}

# GPT retention
R["gpt_ratio"] = {me: float(A[me]["gpt54"].mean() / np.mean([A[me][v].mean() for v in VLMS[:3]])) for me in METHODS[:6]}
R["gpt_ratio_by_cohort"] = {me: [float(A[me]["gpt54"][s].mean() / np.mean([A[me][v][s].mean() for v in VLMS[:3]])) for s in (sl1, sl2)] for me in METHODS[:5]}
# ranks per VLM
R["rank"] = {v: sorted(METHODS, key=lambda me: -A[me][v].mean()) for v in VLMS}
R["rank_by_cohort"] = {f"{v}|{c}": sorted(METHODS, key=lambda me: -A[me][v][s].mean()) for v in VLMS for c, s in (("0-199", sl1), ("200-499", sl2))}

# pair difficulty with independent proxy
ert, v2, mpc = AVG["Ours-ERT"], AVG["M-Attack-v2"], AVG["MPC-Attack"]
proxy = (AVG["FOA-Attack"] + AVG["M-Attack"]) / 2
q = np.quantile(proxy, [1 / 3, 2 / 3])
R["terc"] = {}
for nm, m in [("hard", proxy <= q[0]), ("mid", (proxy > q[0]) & (proxy <= q[1])), ("easy", proxy > q[1])]:
    r = dict(n=int(m.sum()), ert=float(ert[m].mean()), v2=float(v2[m].mean()), mpc=float(mpc[m].mean()), proxy=float(proxy[m].mean()))
    for k, b in (("v2", v2), ("mpc", mpc)):
        d = (ert - b)[m]; bs = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
        r["gain_" + k] = (float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    R["terc"][nm] = r
R["terc_slope"] = {k: float(np.polyfit(proxy, ert - b, 1)[0]) for k, b in (("v2", v2), ("mpc", mpc))}
R["proxy_corr"] = dict(ert=float(np.corrcoef(proxy, ert)[0, 1]), v2=float(np.corrcoef(proxy, v2)[0, 1]), mpc=float(np.corrcoef(proxy, mpc)[0, 1]))
# method correlations
R["corr"] = {f"{a}|{b}": float(np.corrcoef(AVG[a], AVG[b])[0, 1]) for a, b in itertools.combinations(METHODS[:6], 2)}
# failures
best4 = np.max(np.stack([AVG[m] for m in METHODS[1:5]]), axis=0)
R["fail"] = dict(lt03=int((ert < .3).sum()), lt04=int((ert < .4).sum()), ge08=int((ert >= .8).sum()),
                 lose_v2=int((ert < v2).sum()), lose_mpc=int((ert < mpc).sum()), tie_v2=int((ert == v2).sum()), tie_mpc=int((ert == mpc).sum()),
                 pct=[float(np.percentile(ert, p)) for p in (5, 25, 50, 75, 95)],
                 lose_v2_01=int((ert < v2)[sl1].sum()), lose_v2_02=int((ert < v2)[sl2].sum()),
                 lose_mpc_01=int((ert < mpc)[sl1].sum()), lose_mpc_02=int((ert < mpc)[sl2].sum()))
allm = np.mean(np.stack([AVG[m] for m in METHODS[:5]]), axis=0)
R["hard_pairs"] = [(int(PAIRS[i]), float(allm[i]), float(ert[i])) for i in np.argsort(allm)[:10]]
dd = ert - np.maximum(v2, mpc)
R["top_loss"] = [(int(PAIRS[i]), float(dd[i]), float(ert[i]), float(max(v2[i], mpc[i]))) for i in np.argsort(dd)[:8]]
R["top_win"] = [(int(PAIRS[i]), float(dd[i]), float(ert[i]), float(max(v2[i], mpc[i]))) for i in np.argsort(-dd)[:8]]
# ERT score distribution quantisation
R["levels_hist"] = {f"{me}|{v}": [int(np.isclose(A[me][v], l).sum()) for l in np.arange(11) / 10] for me in METHODS[:3] for v in VLMS}
R["asr_curve"] = {f"{me}|{v}": [float((A[me][v] >= t - 1e-9).mean()) for t in np.arange(1, 10) / 10] for me in METHODS for v in VLMS}
# ERT vs best-baseline per VLM threshold dominance
R["dominance"] = {v: all(R["asr_curve"][f"Ours-ERT|{v}"][i] >= max(R["asr_curve"][f"{m}|{v}"][i] for m in METHODS[1:]) - 1e-12 for i in range(9)) for v in VLMS}
# power: CI half-width
R["ci_halfwidth_ert_v2_avg"] = float((R["boot"]["M-Attack-v2|AVG"]["hi"] - R["boot"]["M-Attack-v2|AVG"]["lo"]) / 2)
json.dump(R, open(f"{out}/analysis_500.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OI = {"Ours-ERT": "#D55E00", "M-Attack-v2": "#0072B2", "MPC-Attack": "#009E73", "FOA-Attack": "#CC79A7", "M-Attack": "#E69F00", "X-Transfer-Paired": "#56B4E9", "AttackVLM": "#999999"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
def save(fig, n):
    fig.tight_layout(); fig.savefig(f"{out}/{n}.png"); fig.savefig(f"{out}/{n}.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(8.5, 3.6)); w = .11; xs = np.arange(5)
for i, me in enumerate(METHODS):
    vals = [R["desc"][f"{me}|{v}"]["mean"] for v in VLMS + ["AVG"]]
    errs = [1.96 * R["desc"][f"{me}|{v}"]["se"] for v in VLMS + ["AVG"]]
    ax.bar(xs + (i - 3) * w, vals, w, yerr=errs, color=OI[me], label=me, capsize=1.5, error_kw=dict(lw=.6))
ax.set_xticks(xs); ax.set_xticklabels([VN[v] for v in VLMS + ["AVG"]]); ax.set_ylabel("Mean judge score"); ax.set_ylim(0, .85)
ax.legend(ncol=4, fontsize=7, frameon=False, loc="upper right"); save(fig, "fig1_mean_500")

fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, me in zip(axs, ["M-Attack-v2", "MPC-Attack"]):
    names = list(R["blocks"]); g = [R["blocks"][n]["gain_" + me] for n in names]
    ax.errorbar(range(5), [x[0] for x in g], yerr=[[x[0] - x[1] for x in g], [x[2] - x[0] for x in g]], fmt="o", color=OI["Ours-ERT"], capsize=3)
    ax.axhline(0, color="k", lw=.6); ax.axvline(1.5, color="gray", ls=":", lw=.8)
    ax.set_xticks(range(5)); ax.set_xticklabels(names); ax.set_title(f"ERT − {me} (AvgSim)"); ax.set_xlabel("khối cặp")
axs[0].set_ylabel("Δ AvgSim, CI95"); save(fig, "fig2_gain_by_block")

fig, axs = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True); th = np.arange(1, 10) / 10
for ax, v in zip(axs, VLMS):
    for me in METHODS:
        ax.plot(th, R["asr_curve"][f"{me}|{v}"], color=OI[me], lw=1.6 if me == "Ours-ERT" else 1, label=me)
    ax.set_title(VN[v]); ax.set_xlabel("ngưỡng t")
axs[0].set_ylabel("ASR@t"); axs[0].legend(fontsize=6, frameon=False); save(fig, "fig3_asr_curves_500")

fig, ax = plt.subplots(figsize=(6.5, 3.2)); w = .13
xs = np.arange(2)
for i, me in enumerate(METHODS[:6]):
    ax.bar(xs + (i - 2.5) * .13, [R["all4"][f"{me}|{t}"]["rate"] for t in (0.5, 0.7)], .13, color=OI[me], label=me)
ax.set_xticks(xs); ax.set_xticklabels(["đạt ≥ 0.5 trên cả 4 VLM", "đạt ≥ 0.7 trên cả 4 VLM"]); ax.set_ylabel("tỉ lệ cặp"); ax.legend(fontsize=7, frameon=False, ncol=2)
save(fig, "fig4_all4_success")

fig, axs = plt.subplots(1, 2, figsize=(8, 3.4))
axs[0].scatter(np.maximum(v2, mpc), ert, s=6, alpha=.5, color=OI["Ours-ERT"]); axs[0].plot([0, 1], [0, 1], "k--", lw=.7)
axs[0].set_xlabel("max(M-Attack-v2, MPC) AvgSim"); axs[0].set_ylabel("ERT AvgSim")
nm = ["hard", "mid", "easy"]; xs = np.arange(3)
for i, (k, c) in enumerate([("ert", OI["Ours-ERT"]), ("v2", OI["M-Attack-v2"]), ("mpc", OI["MPC-Attack"])]):
    axs[1].bar(xs + (i - 1) * .27, [R["terc"][n][k] for n in nm], .27, color=c, label={"ert": "Ours-ERT", "v2": "M-Attack-v2", "mpc": "MPC-Attack"}[k])
axs[1].set_xticks(xs); axs[1].set_xticklabels([f"{n}\n(n={R['terc'][n]['n']})" for n in nm]); axs[1].set_xlabel("độ khó (proxy FOA+M-Attack)"); axs[1].legend(fontsize=7, frameon=False)
save(fig, "fig5_pair_difficulty_500")
print("done; csv check max abs diff:", chk)
