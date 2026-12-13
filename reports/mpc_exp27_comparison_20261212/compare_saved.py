"""Audit image identities and compare existing scores; no model execution."""
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import tarfile
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stats(values):
    return {"n": len(values), "AvgSim": sum(values) / len(values),
            "successes_ge_0_5": sum(x >= .5 for x in values),
            "ASR_ge_0_5": sum(x >= .5 for x in values) / len(values)} if values else {"n": 0}


def main():
    inputs = read("outputs/exp27_ert_transfer_20261212/inputs/inputs.json")["pairs"]
    old = read("datasets/h57_mpc200_pack/h57_mpc200_position_map_v1.json")["positions"]
    new = read("datasets/mpc_attack_full_bundle_v1/refs/h57_1000pair_new800_manifest_v1.json")["rows"]
    scores = read("datasets/h57_mpc200_pack/h57_mpc200_victim_scores_v1.json")
    mpc = {r["pair_id"]: r for r in scores["rows"] if r["victim"] == "qwen" and r["arm"] == "MPC"}
    judges = [json.loads(line) for line in (ROOT / "outputs/exp28_head2head_20261212/inputs/exp27_reference/judge_qwen3_vl.jsonl").read_text().splitlines()]
    e27 = {(r["identity"]["pair_id"], r["identity"]["arm"]): r for r in judges}
    bundle = ROOT / "datasets/mpc_attack_full_bundle_v1"
    bundle_hashes = {sha(p.read_bytes()): str(p.relative_to(ROOT)) for p in bundle.rglob("*.png")}
    archived = {}
    for p in (ROOT / "datasets/h57_mpc200_pack/h57_mpc200_downloads_v1").glob("*.tar"):
        with tarfile.open(p) as tar:
            for member in tar.getmembers():
                if not member.name.endswith(".zip"):
                    continue
                with zipfile.ZipFile(io.BytesIO(tar.extractfile(member).read())) as z:
                    for name in z.namelist():
                        if name.startswith("img/0/") and name.endswith(".png"):
                            archived[int(Path(name).stem)] = (sha(z.read(name)), f"{p.relative_to(ROOT)}::{member.name}::{name}")
    rows = []
    for pid in range(20, 60):
        inp = inputs[str(pid)]
        for role in ("source", "target"):
            path = ROOT / "outputs/exp27_ert_transfer_20261212/inputs" / inp[role]["png"]
            assert sha(path.read_bytes()) == inp[role]["png_sha256"]
            assert sha(Image.open(path).convert("RGB").tobytes()) == inp[role]["rgb_sha256"]
        matches = [r for r in old if all(r[f"{role}_rgb_sha256"] == inp[role]["rgb_sha256"] for role in ("source", "target"))]
        assert len(matches) == 1
        match = matches[0]
        new_matches = [r["pair_id"] for r in new if all(r[role]["rgb_sha256"] == inp[role]["rgb_sha256"] for role in ("source", "target"))]
        assert not new_matches
        mr = mpc[match["pair_id"]]
        image_hash, archive = archived[match["position"]]
        assert image_hash == mr["adversarial_image_sha256"]
        row = {"exp27_pair_id": pid, "mpc_pair_id": match["pair_id"], "mpc200_position": match["position"],
               "source_rgb_sha256": inp["source"]["rgb_sha256"], "target_rgb_sha256": inp["target"]["rgb_sha256"],
               "mpc_image_sha256": image_hash, "requested_bundle_image": bundle_hashes.get(image_hash, ""),
               "recovered_image": archive, "MPC_score": mr["score"], "MPC_reference": mr["reference_caption"],
               "MPC_caption": mr["adversarial_caption"]}
        for arm in ("E27A_10V", "E27B_10V_OT", "E27C_10V_ERT"):
            er = e27[pid, arm]
            row[arm] = er["score"]
            row[arm + "_caption"] = er["identity"]["candidate_caption"]
            row["exp27_reference"] = er["identity"]["reference_caption"]
        row["exact_reference_match"] = row["MPC_reference"] == row["exp27_reference"]
        rows.append(row)
    arms = ("MPC_score", "E27A_10V", "E27B_10V_OT", "E27C_10V_ERT")
    result = {"objective": "Compare saved MPC and Exp27 on the same clean source-target image pairs, FOA IDs20-59; each VLM uses its own clean-target caption as judge reference.",
              "comparison_type": "historical descriptive; clean reference captions and caption generation settings may differ",
              "model": "Qwen3-VL-8B", "matched_pairs": len(rows), "source_target_rgb_hash_matches": len(rows),
              "requested_bundle_new800_matches": 0, "requested_bundle_matching_adversarial_pngs": sum(bool(r["requested_bundle_image"]) for r in rows),
              "recovered_old200_png_hash_matches": len(rows), "exact_reference_matches": sum(r["exact_reference_match"] for r in rows),
              "all_pairs": {arm: stats([r[arm] for r in rows]) for arm in arms},
              "exact_reference_subset": {arm: stats([r[arm] for r in rows if r["exact_reference_match"]]) for arm in arms},
              "differences_vs_MPC": {}}
    for arm in arms[1:]:
        diffs = [r[arm] - r["MPC_score"] for r in rows]
        rng = random.Random(20261212)
        boot = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(10000))
        result["differences_vs_MPC"][arm] = {"mean": sum(diffs) / len(diffs), "ci95_percentile": [boot[249], boot[9749]],
            "wins": sum(d > 1e-10 for d in diffs), "ties": sum(abs(d) <= 1e-10 for d in diffs), "losses": sum(d < -1e-10 for d in diffs)}
    (OUT / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "mapping_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (OUT / "mapping_scores.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
