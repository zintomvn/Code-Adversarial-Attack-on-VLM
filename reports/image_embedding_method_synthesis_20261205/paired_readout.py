"""Compare saved endpoint distance and caption deltas on identical FOA pairs."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
DIAG = ROOT / "per_experiment_diagnostics_20261204"
MODELS = ("qwen3_vl", "internvl", "gpt5")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    base = read_json(DIAG / "early_experiment_metrics.json")["E1"]["pairs"]
    scores = {}
    for row in read_csv(ROOT / "final_log_problem_audit_20261204/failure_matrix.csv"):
        key = row["arm"], int(row["pair_id"]), row["model"]
        assert key not in scores
        scores[key] = float(row["score"])
    distances = {}
    for arm in ("E15", "E16", "E18"):
        pairs = read_json(DIAG / f"{arm}_metrics.json")["pairs"]
        distances[arm] = {p["pair_id"]: p["series"]["D"]["last"] for p in pairs}
        assert len(pairs) == len(distances[arm]) == 20
    distances["E22A2"] = {}
    for r in read_csv(ROOT / "transfer_redesign_after_exp22_20261204/per_pair_metrics.csv"):
        i = int(r["pair_id"])
        assert i not in distances["E22A2"]
        distances["E22A2"][i] = float(r["D300"])
        for m in MODELS:
            assert scores["E1", i, m] == float(r[f"{m}_E1"])
            scores["E22A2", i, m] = float(r[f"{m}_score"])
    assert {p["pair_id"] for p in base} == set(range(20)) and len(base) == 20
    print("arm,delta_avg,delta_asr_count,agree,oppose,tie,proxy_up_caption_down_pairs")
    for arm, dist in distances.items():
        assert set(dist) == set(range(20))
        agree = oppose = tie = crossings = 0
        differences, counterexamples = [], []
        for p in base:
            i = p["pair_id"]
            proxy_gain = p["distance_final"] - dist[i]
            for m in MODELS:
                assert scores["E1", i, m] == p["scores"][m]
                crossings += int(scores[arm, i, m] >= 0.5) - int(scores["E1", i, m] >= 0.5)
            delta = mean(scores[arm, i, m] - scores["E1", i, m] for m in MODELS)
            differences.append(delta)
            if abs(delta) < 1e-10 or abs(proxy_gain) < 1e-10:
                tie += 1
            elif delta * proxy_gain > 0:
                agree += 1
            else:
                oppose += 1
                if proxy_gain > 0:
                    counterexamples.append(f"{i:04d}")
        print(f"{arm},{mean(differences):+.5f},{crossings},{agree},{oppose},{tie},"
              + " ".join(counterexamples))


if __name__ == "__main__":
    main()
