"""Model-free audit of actual crop coordinates on the fixed development schedule."""
import ast
import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def crop_schedule():
    source = ROOT/"src/exp/exp28_head2head/vendor/historical_ladder.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    keep = {"INPUT_RES", "CROP_SCALE", "CROP_RATIO", "SEED"}
    tree.body = [n for n in tree.body if
                 (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in keep)
                 or (isinstance(n, ast.FunctionDef) and n.name in {"step_seed", "crop_rectangle"})]
    context = dict(hashlib=hashlib, random=random, math=math)
    exec(compile(tree, str(source), "exec"), context)
    return context["crop_rectangle"]


def main():
    path = ROOT/"experiments/exp30_ert_tuning_20261213/pilot.py"
    spec = importlib.util.spec_from_file_location("pilot", path)
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)
    crop = crop_schedule()
    results = {}
    for mode, radius in [("plain", 0), ("paired0", 0), ("shift", 4), ("shift", 8), ("shift", 12), ("shift", 16)]:
        union, unique, displacement, overlap = [], [], [], []
        for p in pilot.PAIRS:
            for step in range(50):
                original = [crop(p, step, "adv" if i == 0 else f"adv_v{i}") for i in range(10)]
                rects, offsets = pilot.spatial_views(original, mode, p, step, radius)
                pixels = np.zeros((224, 224), dtype=bool)
                for y, x, h, w in rects:
                    if not (0 <= y < y+h <= 224 and 0 <= x < x+w <= 224):
                        raise ValueError(rects)
                    pixels[y:y+h, x:x+w] = True
                union.append(float(pixels.mean()))
                unique.append(len(set(rects)))
                if mode == "plain":
                    continue
                for i, off in enumerate(offsets[::2]):
                    _, _, h, w = original[i]
                    dy, dx = abs(off["dy"]), abs(off["dx"])
                    displacement.append(dy+dx)
                    intersection = max(h-2*dy, 0)*max(w-2*dx, 0)
                    overlap.append(intersection/(2*h*w-intersection))
        row = dict(steps=len(union), mean_union=mean(union), mean_unique=mean(unique))
        if displacement:
            row.update(anchors=len(overlap), zero=displacement.count(0), at_radius=displacement.count(radius),
                       mean_displacement=mean(displacement), mean_iou=mean(overlap))
        results[f"{mode}_{radius}"] = row
    (HERE/"GEOMETRY.json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
