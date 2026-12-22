"""Collect the raw data of the Problem Analysis section into small CSV files.

No model is run. All attacks precede Exp26 and cover FOA pairs 0-19 (300 iterations,
L_inf = 16/255, seed 2023); captions come from Qwen3-VL-8B, InternVL3-8B, and GPT-5, and
GPT-4o-mini scores each caption against the caption of the same VLM on the clean target.

Outputs (in ../data):
  captions.csv         12 attack configurations x 20 targets x 3 VLMs = 720 captions
  clean_captions.csv   captions of the 20 clean targets by Gemma-4-E4B and GPT-5.4; these
                       two captioners are not used to define the matching rules
  gradient_cosine.csv  per-iteration gradient cosines of Exp22A2 (20 pairs x 300 iterations)
  probes.csv           120 same-state one-step probes of Exp22A2
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "reports" / "README.md").is_file())
RAW = Path.home() / "Documents" / "ResearchReports"
CLEAN = ROOT / "outputs" / "exp31_eval_run" / "captions"
PROBES = ROOT / "reports" / "design_transfer_redesign_after_exp22_20261204" / "exp22_metrics.json"
FAILURES = ROOT / "reports" / "eda_log_exp11-18_20261204" / "failure_matrix.csv"

VLMS = ("qwen3_vl", "internvl", "gpt5")
E12_14 = RAW / "osrt_exp12_14_20261203/raw_results/evaluation"
E15_18 = RAW / "osrt_exp15_18_20261203/raw_evaluation_complete/evaluation"
E22 = RAW / "osrt_exp22_slcg_20261204/raw_results"
E1 = RAW / "osrt_ablation_20261201/raw_evaluation_audit/E1"
# label: (evaluation folder, prefix of config_id in rows.json)
ARMS = {
    "E1_global": (E1, "E1_"),
    "BASELINE_global_local_ot": (E1, "LocalOT_historical"),
    "E2_visual_anchor": (E1.parent / "E2", "E2_"),
    "E3_text_centroid": (
        RAW / "osrt_exp3_6_20261201/exp3_deep_analysis/raw/evaluation/E3_OSRT_text_centroid", "E3_"),
    "E4.1_multi_resolution": (
        RAW / "osrt_exp7_exp41_20261202/raw_results/evaluation/E41_OSRT_crop_multi_resolution", "E41_"),
    "E11_half_step": (RAW / "osrt_exp8_onward_20261202/raw_results/evaluation/E11_OSRT_half_step", "E11_"),
    "E12_calibrated_text": (E12_14 / "E12_OSRT_target_calibrated_text", "E12_"),
    "E12C_image_only": (E12_14 / "E12C_OSRT_image_attraction_control", "E12C_"),
    "E15_five_crops": (E15_18 / "E15_OSRT_five_large_crops", "E15_"),
    "E16_feasible_pixels": (E15_18 / "E16_OSRT_feasible_pixels", "E16_"),
    "E18_mild_photos": (E15_18 / "E18_OSRT_mild_photos", "E18_"),
    "E22A2_global_patch_prototypes": (E22 / "evaluation/E22A2_OSRT_projected_euclidean", "E22A2_"),
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(name, rows):
    path = HERE.parent / "data" / name
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def attack_captions():
    out = []
    for arm, (folder, prefix) in ARMS.items():
        for vlm in VLMS:
            captions = load(folder / vlm / "captions.json")
            rows = [r for r in load(folder / vlm / "rows.json") if r["config_id"].startswith(prefix)]
            assert sorted(r["pair_id"] for r in rows) == list(range(20)), (arm, vlm)
            for r in sorted(rows, key=lambda r: r["pair_id"]):
                out.append({
                    "arm": arm, "pair_id": r["pair_id"], "vlm": vlm, "score": r["score"],
                    "clean_target_caption": captions[r["reference"]]["caption"],
                    "adversarial_caption": captions[r["candidate"]]["caption"],
                })
    # Cross-check the scores against the independently archived 11-arm score table.
    with FAILURES.open(newline="", encoding="utf-8") as f:
        archived = {(r["arm"], int(r["pair_id"]), r["model"]): float(r["score"]) for r in csv.DictReader(f)}
    short = {a: a.split("_")[0].replace("E4.1", "E4_1") for a in ARMS}
    checked = [(short[r["arm"]], r["pair_id"], r["vlm"]) for r in out]
    assert all(archived[k] == r["score"] for k, r in zip(checked, out) if k in archived)
    assert sum(k in archived for k in checked) == len(archived) == 660
    return out


def clean_captions():
    out = []
    for name in ("gemma4_e4b", "gpt54"):
        for line in (CLEAN / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["method"] == "clean_target" and r["pair_id"] < 20:
                out.append({"captioner": name, "pair_id": r["pair_id"], "caption": r["caption"]})
    assert len(out) == 40
    return out


def gradient_cosines():
    out = []
    for path in sorted((E22 / "production").rglob("trajectory.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            d = r["local_diagnostics"]["L_A2"]
            out.append({
                "pair_id": r["pair_id"], "iteration": r["step"],
                "cos_attraction_local": d["G_local_cosine"],
                "cos_repulsion_local": d["O_local_cosine"],
                "cos_global_local": d["base_local_cosine"],
                "local_over_global_norm": d["local_over_base_norm"],
            })
    assert len(out) == 6000
    return out


def probes():
    rows = load(PROBES)["probes"]
    assert len(rows) == 120
    return [{"pair_id": p["pair_id"], "iteration": p["step"],
             **{f"{name}_{column}": p[source][key]
                for name, key in (("attraction", "G"), ("repulsion", "O"), ("local", "L_A2"))
                for column, source in (("change_without_local", "base_minus_before"),
                                       ("change_with_local", "with_minus_before"))}} for p in rows]


if __name__ == "__main__":
    write("captions.csv", attack_captions())
    write("clean_captions.csv", clean_captions())
    write("gradient_cosine.csv", gradient_cosines())
    write("probes.csv", probes())
