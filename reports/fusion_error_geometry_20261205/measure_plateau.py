"""Paired offline audit of the fixed post-update monitor in Exp1 and Exp16."""
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
MECHANISM = REPORTS / "proxy_failure_mechanism_20261205"


def load(path):
    return json.loads(path.read_bytes())


def traces(sources, arm):
    curves = {}
    for name, expected in sources.items():
        path = Path(name)
        if path.name != "trajectory.jsonl":
            continue
        pair = int(path.parent.name)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected or pair in curves:
            raise ValueError(f"Invalid trace: {path}")
        rows = [json.loads(line) for line in data.splitlines()]
        expected_keys = [(pair, arm, i) for i in range(1, 301)]
        if [(r["pair_id"], r["arm"], r["step"]) for r in rows] != expected_keys:
            raise ValueError(f"Invalid sample or step: {path}")
        curves[pair] = [1 - r["fixed_distance_after"] for r in rows]
    if set(curves) != set(range(20)):
        raise ValueError("Expected FOA pairs 0000–0019")
    values = np.array([curves[i] for i in range(20)])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite cosine")
    return values


def describe(values, draws):
    return dict(mean=float(values.mean()),
                paired_id_bootstrap_95=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist(),
                positive_pairs=int(np.sum(values > 0)), per_id=values.tolist())


def main():
    e1 = load(MECHANISM / "E1_recovered_curve_summary.json")
    e16 = load(REPORTS / "per_experiment_diagnostics_20261204" / "E16_metrics.json")
    curves = {"E1": traces(e1["source_sha256"], "E1_OSRT_no_OT"),
              "E16": traces(e16["sources"], e16["arm"])}
    draws = np.random.default_rng(20261205).integers(0, 20, size=(100_000, 20))
    measures = {}
    for arm, values in curves.items():
        arm_metrics = {"cosine_300": values[:, -1], "gain_250_to_300": values[:, -1] - values[:, 249]}
        for window in (25, 50, 100):
            times = np.arange(window) - (window - 1) / 2
            arm_metrics[f"slope_last_{window}"] = values[:, -window:] @ times / (times @ times)
        measures[arm] = arm_metrics
    measures["E16_minus_E1"] = {k: values - measures["E1"][k] for k, values in measures["E16"].items()}
    result = {arm: {k: describe(v, draws) for k, v in metrics.items()} for arm, metrics in measures.items()}
    for arm in curves:
        small = ((abs(measures[arm]["slope_last_50"]) <= .00002) &
                 (abs(measures[arm]["gain_250_to_300"]) <= .002))
        result[arm]["historical_small_change_ids"] = np.flatnonzero(small).tolist()
    gradients = {}
    for pair in (0, 6, 10):
        j = load(MECHANISM / "mdiag01_results" / f"{pair:04d}.json")
        norm, cos = j["gradient_norms"], j["gradient_pair_cosines"]
        cross = norm["G_image"] * norm["G_text"] * cos["G_image__G_text"]
        projected = {k: (norm[k]**2 + cross) / norm["G"]**2 for k in ("G_image", "G_text")}
        if abs(sum(projected.values()) - 1) > 1e-4:
            raise ValueError(f"Gradient split mismatch: {pair}")
        gradients[pair] = dict(text_to_image_norm=norm["G_text"] / norm["G_image"],
                               projected_fraction=projected, cos_D_GO=cos["D__GO"])
    result["E16_endpoint_gradients"] = gradients
    (HERE / "plateau_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
