"""Make text distractors from another image's FINER concepts."""

import argparse
import json
from pathlib import Path


KINDS = ("object", "attribute", "relation")


def image_phrases(row, kind):
    return {
        phrase.casefold(): phrase
        for concept in row["concepts"]
        if (phrase := concept[kind]["phrase"].strip())
    }


def build_samples(rows):
    for kind in KINDS:
        pools = [image_phrases(row, kind) for row in rows]
        for row, positives in zip(rows, pools, strict=True):
            donor = next(
                (
                    (other["image"], phrase)
                    for other, phrases in zip(rows, pools, strict=True)
                    if other["image_sha256"] != row["image_sha256"]
                    for key, phrase in phrases.items()
                    if key not in positives
                ),
                None,
            )
            if positives and donor:
                yield {
                    "image": row["image"], "kind": kind,
                    "positive_phrases": list(positives.values()),
                    "distractor_image": donor[0], "distractor_phrase": donor[1],
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("concepts", type=Path, help="One JSONL file produced by concept.py.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.concepts.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    samples = list(build_samples(rows))
    if not samples:
        raise ValueError("At least two images with different concept phrases are needed.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"Wrote {len(samples)} distractor rows to {args.output}")


if __name__ == "__main__":
    main()
