"""Decompose the fixed full-image cosine using saved scalar products only."""
import hashlib
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
CHECKPOINTS = {1, 50, 150, 250, 300}


def load(path):
    return json.loads(path.read_bytes())


def geometry(image_cos, text_cos, rho):
    # Coordinates in the orthonormal basis (visual target, residual caption).
    sine = sqrt(1 - rho**2)
    caption_coordinate = (text_cos - rho * image_cos) / sine
    norm = sqrt(0.52 + 0.48 * rho)
    fused_visual = (0.6 + 0.4 * rho) / norm
    fused_caption = 0.4 * sine / norm
    residual_sq = 1 - image_cos**2 - caption_coordinate**2
    if residual_sq < -1e-6:
        raise ValueError("Inconsistent scalar products")
    visual = (image_cos - fused_visual)**2 / 2
    caption = (caption_coordinate - fused_caption)**2 / 2
    outside = max(0.0, residual_sq) / 2
    # Cosine of the two image descriptors (x, <x,t>), using a common caption.
    paired_cosine = (image_cos + text_cos * rho) / sqrt((1 + text_cos**2) * (1 + rho**2))
    return dict(visual=visual, caption_axis=caption, outside=outside,
                D=visual + caption + outside, clean_D=1 - fused_visual,
                image_cos=image_cos, text_cos=text_cos, rho=rho,
                caption_coordinate=caption_coordinate, fused_caption=fused_caption,
                paired_cosine=paired_cosine)


def average(rows):
    return {k: mean(row[k] for row in rows) for k in rows[0]}


def readout(images, texts, rhos, logged):
    if len(images) != 3 or len(texts) != 3 or len(rhos) != 3:
        raise ValueError("Expected three encoders")
    result = average([geometry(*values) for values in zip(images, texts, rhos)])
    error = abs(result["D"] - logged)
    if not error < 1e-6:
        raise ValueError(f"Logged distance differs by {error}")
    return result, error


def audit_arm(label, angles):
    manifest = load(REPORTS / "per_experiment_diagnostics_20261204" / f"{label}_metrics.json")
    checkpoints = defaultdict(list)
    endpoints = {}
    max_error = 0.0
    for source in manifest["sources"]:
        path = Path(source["path"])
        if path.name != "trajectory.jsonl":
            continue
        pair = int(path.parent.name)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != source["sha256"] or pair in endpoints:
            raise ValueError(f"Unexpected input {path}")
        if label == "E11" and source["sha256"] != angles[pair]["trace_sha256"]:
            raise ValueError(f"Fusion calibration mismatch for {pair}")
        lines = data.splitlines()
        if len(lines) != 300:
            raise ValueError(f"Incomplete trace for {pair}")
        for step, line in enumerate(lines, 1):
            row = json.loads(line)
            if (row["pair_id"], row["step"], row["arm"]) != (pair, step, manifest["arm"]):
                raise ValueError(f"Trace mismatch in {path} at step {step}")
            value, error = readout(row["post_full_image_target_cosines"],
                                   row["post_full_image_text_cosines"],
                                   angles[pair]["target_image_text_cosines"],
                                   row["fixed_distance_after"])
            max_error = max(max_error, error)
            if step in CHECKPOINTS:
                checkpoints[step].append(value)
        endpoints[pair] = value
    if set(endpoints) != set(range(20)):
        raise ValueError(f"Incomplete panel for {label}")
    return dict(max_D_error=max_error, checkpoints={s: average(v) for s, v in checkpoints.items()},
                endpoints=endpoints)


def main():
    import numpy as np
    from scipy.stats import spearmanr

    inferred = load(REPORTS / "cross_experiment_eda_20261202" / "fusion_geometry_inference.json")
    angles = {p["pair"]: p for p in inferred["pairs"]}
    result = {label: audit_arm(label, angles) for label in ("E11", "E12", "E12C")}
    direct = {}
    for pair in (0, 6, 10):
        data = load(REPORTS / "proxy_failure_mechanism_20261205" /
                    "mdiag01_results" / f"{pair:04d}.json")
        endpoint = data["D_repeat_metrics"][0]
        rhos = data["target_image_text_rho"]
        row, error = readout(endpoint["target_image"], endpoint["target_text"], rhos,
                             data["endpoint_D_logged"])
        direct[pair] = dict(**row, D_error=error, clean_D_error=abs(row["clean_D"] - data["clean_target"]["D"]))
    result["E16_direct"] = direct
    # Keep the three judge scores clustered by image ID and retain all ties.
    # Quantize only the historical score sum (three scores in tenths).
    validation = {}
    score_sums = {}
    for label in ("E11", "E12", "E12C"):
        scores = load(REPORTS / "per_experiment_diagnostics_20261204" / f"{label}_metrics.json")
        pairs = result[label]["endpoints"]
        ids = sorted(pairs)
        score_sum = {p["pair_id"]: round(30 * p["score"]) for p in scores["pairs"]}
        score_sums[label] = score_sum
        validation[label] = {}
        for metric in ("D", "image_cos", "paired_cosine"):
            direction = -1 if metric == "D" else 1
            values = [direction * pairs[i][metric] for i in ids]
            validation[label][metric] = float(spearmanr(values, [score_sum[i] for i in ids]).statistic)
    result["score_rank_correlations_n20"] = validation
    differences = np.array([score_sums["E12"][i] - score_sums["E12C"][i] for i in range(20)])
    draws = np.random.default_rng(20261205).choice(differences, size=(100_000, 20), replace=True)
    result["E12_minus_E12C_caption"] = dict(
        mean=float(differences.mean() / 30), ci95=np.percentile(draws.mean(axis=1) / 30, [2.5, 97.5]).tolist(),
        wins=int(sum(differences > 0)), ties=int(sum(differences == 0)), losses=int(sum(differences < 0)))
    (HERE / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
