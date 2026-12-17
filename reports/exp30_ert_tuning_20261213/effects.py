"""Analyze the frozen Exp30 grid only after independent receipt verification."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

CONFIGS = ["plain", "paired0", "shift", "shift_r15_l25", "shift_r15_l75", "shift_r45_l25", "shift_r45_l75"]
PAIRS = list(range(20, 28))


def analyze(screen):
    if screen["steps"] != 50 or screen.get("complete_dev_grid") is not True or screen["provisional"]:
        raise ValueError("A complete 50-step screen is required")
    rows = {(r["config"], r["pair_id"]): r for r in screen["rows"]}
    if len(screen["rows"]) != 56 or set(rows) != {(c, p) for c in CONFIGS for p in PAIRS}:
        raise ValueError("Duplicate or missing pair/config")
    metrics = ["panel_D", "entity_cos", "edge_cos"]
    matrix = np.array([[[rows[c, p][m] for p in PAIRS] for c in CONFIGS] for m in metrics], dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite endpoint")
    scores = matrix[0]

    def rank(a):
        return sorted(CONFIGS, key=lambda c: (a[CONFIGS.index(c)].mean(), c))

    order = rank(scores)
    if order != [r["config"] for r in screen["ranking"]]:
        raise ValueError("Inconsistent ordering")
    winners = {p: rank(np.delete(scores, i, axis=1))[0] for i, p in enumerate(PAIRS)}
    ix = np.random.default_rng(0).integers(0, len(PAIRS), size=(10000, len(PAIRS)))
    out = {"rank": order, "winner_after_omitting": winners, "win_counts": dict(Counter(winners.values()))}
    for m, values in zip(metrics, matrix):
        plain, paired, shift, ll, lh, hl, hh = values
        contrasts = {
            "shift_minus_paired0": shift-paired,
            "shift_minus_plain": shift-plain,
            "rho_high_minus_low": ((hl-ll)+(hh-lh))/2,
            "lambda_high_minus_low": ((lh-ll)+(hh-hl))/2,
            "interaction": (hh-lh)-(hl-ll),
            "center_minus_corners": shift-(ll+lh+hl+hh)/4,
            "selected_minus_plain": values[CONFIGS.index(order[0])]-plain,
        }
        out[m] = {}
        for label, d in contrasts.items():
            out[m][label] = dict(mean=float(d.mean()), below_zero=int((d < 0).sum()),
                                 above_zero=int((d > 0).sum()), by_pair=d.tolist(),
                                 descriptive_interval=np.quantile(d[ix].mean(1), [.025, .975]).tolist())
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    args = parser.parse_args()
    results = analyze(json.loads(args.screen.read_bytes()))
    print(json.dumps(results, indent=2, allow_nan=False))
