"""Read frozen caption exports only. Run from the repository root with Python and NumPy."""
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
O27 = ROOT / "outputs/exp27_ert_transfer_20261212"
O28 = ROOT / "outputs/exp28_head2head_20261212/ert_mpc_quantized_audit"
M2 = ["qwen3_vl", "internvl"]
M4 = M2 + ["gemma4_e4b", "gpt54"]
A, B, C = "E27A_10V", "E27B_10V_OT", "E27C_10V_ERT"
COLORS = set("white black red blue green yellow pink purple brown gray grey orange".split())
NUMBERS = set("two three four five six seven eight nine ten".split())


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected data release {path}")
    return path


def scores(archive, prefix, field, models, ids, arms):
    rows = {}
    with ZipFile(archive) as z:
        for m in models:
            caps = {}
            for r in map(json.loads, z.read(f"{prefix}captions/{m}.jsonl").splitlines()):
                key = r["pair_id"], r[field]
                if r["status"] != "ok" or key in caps or r["model"] != m:
                    raise ValueError(key)
                caps[key] = r
            for r in map(json.loads, z.read(f"{prefix}judge/{m}.jsonl").splitlines()):
                i = r["identity"]
                p, arm = i["pair_id"], i[field]
                ref, cand = caps[p, "clean_target"], caps[p, arm]
                key = p, m, arm
                if (key in rows or i["model"] != m or i["judge"] != "gpt-4o-mini"
                        or i["reference_caption"] != ref["caption"] or i["candidate_caption"] != cand["caption"]
                        or not 0 <= r["score"] <= 1):
                    raise ValueError(key)
                rows[key] = (r["score"], ref["caption"], cand["caption"], cand["image_sha256"])
    if set(rows) != {(p, m, a) for p in ids for m in models for a in arms}:
        raise ValueError("Unexpected coverage")
    return rows


def summary(d):
    ix = np.random.default_rng(0).integers(0, len(d), size=(10000, len(d)))
    d = np.round(d, 10)
    return dict(delta=float(d.mean()), ci95=np.quantile(d[ix].mean(1), [.025, .975]).tolist(),
                win=int((d > 0).sum()), tie=int((d == 0).sum()), loss=int((d < 0).sum()))


def contrast(x, y, models):
    d = x-y
    out = {m: summary(d[:, j]) for j, m in enumerate(models)}
    out["macro"] = summary(d.mean(1))
    out["worst_per_pair"] = summary(x.min(1)-y.min(1))
    for t in [.5, .7]:
        out[f"all_ge_{t}"] = [int((a.min(1) >= t).sum()) for a in (x, y)]
        out[f"joint_change_{t}"] = summary((x.min(1) >= t).astype(float)-(y.min(1) >= t))
    return out


def words(s, vocab):
    return set(re.findall("[a-z]+", s.lower().replace("grey", "gray"))) & vocab


def lexical(data, models, ids, arms, vocab):
    counts = {}
    for arm in arms:
        ref_count = retained = extra = 0
        for p in ids:
            for m in models:
                _, ref, cand, _ = data[p, m, arm]
                a, b = words(ref, vocab), words(cand, vocab)
                ref_count += bool(a)
                retained += bool(a) and a <= b
                extra += bool(b-a)
        counts[arm] = dict(ref_has_token=ref_count, retained_all=retained, any_extra=extra)
    return counts


def main():
    p27, p28 = range(20, 60), range(100)
    j = scores(checked(O27/"exp27_judge_checkpoint.zip",
                       "63f0b55fc3d9c7dea2cd71a315bd4872c8b80dfc5041364b64b46cc4222ce504"),
               "", "arm", M2, p27, [A, B, C])
    k = scores(checked(O28/"exp28_ert_mpc_export.zip",
                       "ab7e71605da59498345bbc032e206c6e1dad318b3913e4cb7962e2372bb3fa4d"),
               "run/", "method", M4, p28, ["ERT", "MPC"])
    with ZipFile(checked(O27/"exp27_summary.zip",
                         "9a8e3addfc2419433a892f418044656a5d6bde5493fbefaab051a5bde080da1a")) as z:
        saved = {r["pair_id"]: r for r in json.loads(z.read("summary.json"))["pairs"]}
    g = json.loads(checked(ROOT/"src/exp/exp28_head2head/graphs.json",
                           "6f6fa7079a59885fc5fb9ec2fd26f08a9d769d412d47a776b4038a9075745da0").read_bytes())["pairs"]
    x, y, z = [np.array([[j[p, m, a][0] for m in M2] for p in p27]) for a in [C, B, A]]
    u, v = [np.array([[k[p, m, a][0] for m in M4] for p in p28]) for a in ["ERT", "MPC"]]
    result = {"27_C-B": contrast(x, y, M2), "27_C-A": contrast(x, z, M2),
              "28_ERT-MPC": contrast(u, v, M4), "28_without_gpt54": summary((u-v)[:, :3].mean(1)),
              "28_Qwen_Intern": summary((u-v)[:, :2].mean(1)),
              "28_failure_count_per_model": (u < .5).sum(0).tolist(),
              "28_unique_failures_by_model": ((u < .5) & ((u < .5).sum(1) == 1)[:, None]).sum(0).tolist()}
    pairs = [(j[p, m, C], k[p, m, "ERT"]) for p in p27 for m in M2]
    result["overlap_80"] = {name: sum(a[i] == b[i] for a, b in pairs)
                            for i, name in enumerate(["score", "ref", "candidate", "png"])}
    identical = [(a, b) for a, b in pairs if a[1:3] == b[1:3]]
    result["identical_judge_text"] = [len(identical), sum(a[0] != b[0] for a, b in identical)]
    for baseline, s in [(B, y), (A, z)]:
        improved = [all(saved[p][f"{metric}_{C}"] > saved[p][f"{metric}_{baseline}"]
                        for metric in ("entity", "relation")) for p in p27]
        result[f"27_both_proxy_up_vs_{baseline}"] = summary((x-s).mean(1)[improved])
    for name, vocab in [("color", COLORS), ("count", NUMBERS)]:
        result[f"27_{name}"] = lexical(j, M2, p27, [A, B, C], vocab)
        result[f"28_{name}"] = lexical(k, M4, p28, ["ERT", "MPC"], vocab)
    color_nodes = {p: sum(bool(words(e, COLORS)) for e in g[str(p)]["entities"]) for p in p28}
    result["graph_color"] = dict(any_ids=[p for p in p28 if color_nodes[p]],
                                multi_ids=[p for p in p28 if color_nodes[p] >= 2])
    result["graph_edges"] = sum(len(r["edges"]) for r in g.values())
    result["graph_predicates"] = len({e[2] for r in g.values() for e in r["edges"]})
    path = HERE/"SAVED_AUDIT.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
