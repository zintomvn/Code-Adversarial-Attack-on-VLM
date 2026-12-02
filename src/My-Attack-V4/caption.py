"""Read and verify the offline caption dataset before Stage 2."""

import argparse
import hashlib
import json
import re
from itertools import islice
from pathlib import Path, PurePosixPath


DEFAULT_CAPTION_BANK = (
    Path(__file__).resolve().parents[2]
    / "datasets/caption_banks/my-attack-v4/qwen3-vl-8b-instruct"
)
ROLE_FOLDERS = {"source": "bigscale", "target": "target_images"}
CAPTIONS_PER_IMAGE = 10


def read_bank(path, limit=None):
    """Read one role's JSONL and validate caption count and image identifiers."""
    folder = ROLE_FOLDERS[path.stem]
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in islice(stream, limit):
            row = json.loads(line)
            image = PurePosixPath(row["image"])
            if (len(image.parts) < 2 or image.parts[0] != folder
                    or ".." in image.parts or image in records):
                raise ValueError(f"Unexpected or duplicate image {image} in {path}")
            captions = row["captions"]
            if (not isinstance(captions, list) or len(captions) != CAPTIONS_PER_IMAGE
                    or any(not isinstance(text, str) or not text.strip() for text in captions)
                    or len({" ".join(re.findall(r"\w+", text.casefold())) for text in captions})
                    != CAPTIONS_PER_IMAGE):
                raise ValueError(f"Expected 10 distinct captions for {image} in {path}")
            records[image] = row
    if not records:
        raise ValueError(f"Empty caption bank: {path}")
    return records


class SavedCaptionBank:
    def __init__(self, directory, source_root, target_root):
        directory = Path(directory)
        self.roots = {"source": Path(source_root).resolve(), "target": Path(target_root).resolve()}
        self.records = {role: read_bank(directory / f"{role}.jsonl") for role in ROLE_FOLDERS}

    def captions(self, role, image_path):
        path = Path(image_path).resolve()
        relative = path.relative_to(self.roots[role])
        image = PurePosixPath(ROLE_FOLDERS[role], relative.as_posix())
        row = self.records[role].get(image)
        if row is None:
            raise ValueError(f"Missing precomputed {role} captions for {image}")
        if row["image_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Caption bank image hash mismatch for {image}")
        return list(row["captions"])

    def pair(self, source_path, target_path):
        return self.captions("source", source_path), self.captions("target", target_path)


def main():
    parser = argparse.ArgumentParser(description="Validate the saved caption bank.")
    parser.add_argument("--caption-bank", type=Path, default=DEFAULT_CAPTION_BANK)
    parser.add_argument(
        "--image-root", type=Path,
        default=DEFAULT_CAPTION_BANK.parents[2] / "resources/images",
    )
    parser.add_argument("--limit", type=int, help="Check at most this many images per role.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    bank = SavedCaptionBank(args.caption_bank, args.image_root / "bigscale", args.image_root / "target_images")
    for role, records in bank.records.items():
        checked = 0
        for path in islice(records, args.limit):
            bank.captions(role, args.image_root / path.as_posix())
            checked += 1
        print(f"{role}: {checked} images × {CAPTIONS_PER_IMAGE} captions verified")


if __name__ == "__main__":
    main()
