"""Reproduce angular bounds and retrieval measurements from cached inputs."""

import csv
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src/exp/analysis"), str(HERE.parent / "fusion_error_geometry_20261205")]

from exp23_fusion_geometry import angles, clean_retrieval, polar_summary
from measure_plateau import MECHANISM, REPORTS, load, traces


def trace_results(curves):
    results = {}
    for window in (25, 50, 100):
        rows = []
        for pair_id, curve in enumerate(curves):
            scores = curve[-window:]
            theta = angles(scores)
            sums = theta[:, None] + theta[None, :]
            distinct = np.triu_indices(window, k=1)
            upper = np.minimum(sums, 360 - sums)[distinct].max()
            rows.append(dict(pair_id=pair_id, **polar_summary(scores),
                             radius_lower_deg=float(np.ptp(theta) / 2),
                             diameter_upper_deg=float(upper)))
        results[str(window)] = rows
    return results


def clean_results():
    archive = Path("outputs/analysis/embedding-text/gt_eda_embedding/gt_eda_embedding")
    root = ROOT / archive
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        selected = [row for row in csv.DictReader(stream)
                    if row["role"] == "target" and row["split"] == "eda_holdout"]
    with (root / "captions.csv").open(encoding="utf-8", newline="") as stream:
        captions = {(row["image_id"], row["caption_id"]): row for row in csv.DictReader(stream)}
    ids = [row["image_id"] for row in selected]
    if not len(set(row["sha256"] for row in selected)) == len(ids) > 1:
        raise ValueError("Expected distinct clean target images")
    arrays = {"query": [], "visual": [], "caption": []}
    revisions = set()
    for row in selected:
        ident = row["image_id"]
        caption = captions[ident, "0"]
        if (caption["style"] != "generic" or not caption["model"].startswith("llava-hf/")
                or caption["sha256"] != row["sha256"]):
            raise ValueError(f"Unexpected caption provenance for {ident}")
        with np.load(root / "embeddings" / "l14" / f"{ident}.npz", allow_pickle=False) as data:
            arrays["query"].append(data["crop_global_image"])
            arrays["visual"].append(data["global_image"])
            arrays["caption"].append(data["global_text"][0])
            revisions.add(str(data["model_revision"].item()))
    if len(revisions) != 1:
        raise ValueError("Expected a single encoder revision")
    return dict(archive=archive.as_posix(), split="eda_holdout", role="target", encoder="l14",
                model_revision=revisions.pop(), caption_id=0,
                **clean_retrieval(dict(**arrays, query_ids=ids, gallery_ids=ids)))


def main():
    e1 = load(MECHANISM / "E1_recovered_curve_summary.json")
    e16 = load(REPORTS / "per_experiment_diagnostics_20261204" / "E16_metrics.json")
    curve_sets = {"Exp1": traces(e1["source_sha256"], "E1_OSRT_no_OT"),
                  "Exp16": traces(e16["sources"], e16["arm"])}
    results = dict(execution="local CPU, retrospective",
                   trace_rows=sum(curves.size for curves in curve_sets.values()),
                   trace={arm: trace_results(curves) for arm, curves in curve_sets.items()},
                   clean_retrieval=clean_results())
    (HERE / "retrospective_results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
