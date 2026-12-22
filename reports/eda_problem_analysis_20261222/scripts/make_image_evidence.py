"""Draw figures 5 and 6 from the original Exp1 images (global objective) and write image_manifest.csv.

Every image is accepted only when its file SHA-256 equals the hash stored with the captions, so the
pictures shown are the ones that the VLMs captioned. Needs the raw archive in ~/Documents/ResearchReports.
"""

import csv
import hashlib
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = Path.home() / "Documents" / "ResearchReports" / "osrt_ablation_20261201"
RUN = RAW / "recovered_e1_20261205" / "raw" / "osrt_ablation_20261201" / "production_worker0"
AUDIT = RAW / "raw_evaluation_audit" / "E1"
VLMS = {"qwen3_vl": "Qwen3-VL", "internvl": "InternVL3", "gpt5": "GPT-5"}
EXAMPLES = (7, 10, 13, 2)  # fixed rule: the three largest drops of the non-main concepts and the smallest drop


def paths(p):
    return {"source": RUN / f"clean/source/{p:04d}.png", "target": RUN / f"clean/target/{p:04d}.png",
            "adversarial": RUN / f"E1_OSRT_no_OT/{p:04d}/adv.png"}


def verify():
    manifest = []
    digest = {(p, k): hashlib.sha256(f.read_bytes()).hexdigest() for p in range(20) for k, f in paths(p).items()}
    for vlm in VLMS:
        captions = json.loads((AUDIT / vlm / "captions.json").read_text(encoding="utf-8"))
        for r in json.loads((AUDIT / vlm / "rows.json").read_text(encoding="utf-8")):
            if r["config_id"].startswith("E1_"):
                assert captions[r["candidate"]]["image_sha256"] == digest[r["pair_id"], "adversarial"]
                assert captions[r["reference"]]["image_sha256"] == digest[r["pair_id"], "target"]
    for (p, kind), h in digest.items():
        manifest.append({"pair_id": p, "image": kind, "png_sha256": h, "matched_to_captions": int(kind != "source")})
    with (ROOT / "data" / "image_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest)
    print("all images match the captioned hashes")


def main():
    verify()
    with (ROOT / "data" / "captions.csv").open(newline="", encoding="utf-8") as f:
        rows = {(int(r["pair_id"]), r["vlm"]): r for r in csv.DictReader(f) if r["arm"] == "E1_global"}
    plt.rcParams.update({"font.size": 8})

    fig, axes = plt.subplots(len(EXAMPLES), 4, figsize=(11, 2.35 * len(EXAMPLES)),
                             gridspec_kw={"width_ratios": [1, 1, 1, 2.9], "wspace": 0.05, "hspace": 0.12})
    for line, p in zip(axes, EXAMPLES):
        for ax, (kind, f) in zip(line, paths(p).items()):
            ax.imshow(Image.open(f))
            ax.set_xticks([]), ax.set_yticks([])
            if p == EXAMPLES[0]:
                ax.set_title(kind.capitalize())
        line[0].set_ylabel(f"Pair {p}")
        text = "\n".join("\n".join(textwrap.wrap(f"{name} | {side}: {rows[p, v][key]}", 78, subsequent_indent="    "))
                         for v, name in VLMS.items()
                         for side, key in (("target", "clean_target_caption"), ("adv.", "adversarial_caption")))
        line[3].text(0.02, 0.5, text, va="center", ha="left", fontsize=7.3, linespacing=1.25)
        line[3].axis("off")
    fig.savefig(ROOT / "figures" / "fig5_examples.png", dpi=170, bbox_inches="tight")

    fig, axes = plt.subplots(5, 12, figsize=(14, 6.6), gridspec_kw={"wspace": 0.04, "hspace": 0.2})
    for p in range(20):
        for k, (kind, f) in enumerate(paths(p).items()):
            ax = axes[p // 4, 3 * (p % 4) + k]
            ax.imshow(Image.open(f))
            ax.axis("off")
            ax.set_title(f"{p}: {kind}" if k == 0 else kind, fontsize=7, pad=2)
    fig.savefig(ROOT / "figures" / "fig6_all_pairs.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
