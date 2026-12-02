"""Run the vendored FINER extractors on a V4 caption bank."""

import argparse
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from caption import DEFAULT_CAPTION_BANK, ROLE_FOLDERS, read_bank


FINER = Path(__file__).resolve().with_name("vendor") / "finer"
OUTPUT = DEFAULT_CAPTION_BANK.parents[2] / "concept_banks/my-attack-v4/finer"
TASKS = {
    "object": ("obj", "objects_phrase"),
    "attribute": ("attr", "attribute_phrase"),
    "relation": ("rel", "relation_phrase"),
}


def read_captions(bank, limit, selection):
    rows = []
    images = {}
    for role in ROLE_FOLDERS:
        images[role] = {}
        for bank_row in read_bank(bank / f"{role}.jsonl", limit).values():
            image = bank_row["image"]
            images[role][image] = {
                "image": image, "image_sha256": bank_row["image_sha256"], "concepts": [],
            }
            for index, caption in enumerate(bank_row["captions"]):
                key = (role, image, index)
                rows.append((key, caption))
    if selection is not None:
        requested = [json.loads(line) for line in selection.read_text(encoding="utf-8").splitlines()]
        available = dict(rows)
        rows = []
        seen = set()
        for row in requested:
            role, image, index = key = (row["role"], row["image"], row["caption_index"])
            if (key in seen or available.get(key) != row["caption"]
                    or images[role][image]["image_sha256"] != row["image_sha256"]):
                raise ValueError(f"Selection does not match the caption bank: {key}")
            seen.add(key)
            rows.append((key, row["caption"]))
        if not rows:
            raise ValueError("The selection is empty.")
    return rows, images


def extract(rows, work):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    # The original scripts import params and general_utils as top-level modules.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (FINER, FINER / "utils")))}
    original = FINER / "params.py"
    import runpy

    defaults = runpy.run_path(str(original))
    input_dir = work / "input"
    input_dir.mkdir()
    filename = "train-captions.parquet"
    pq.write_table(pa.table({"caption": [caption for _, caption in rows]}), input_dir / filename)
    results = [{"caption_index": index, "caption": caption} for (_, _, index), caption in rows]
    metadata = {}
    snapshots = {}
    for kind, (suffix, field) in TASKS.items():
        parser = defaults[f"build_generate_{suffix}_parser"]()
        options = parser.parse_args(["--data-dir", str(input_dir)])
        if options.model not in snapshots:
            snapshots[options.model] = snapshot_download(
                options.model, allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken"],
            )
        model = snapshots[options.model]
        sidecar = work / "sidecars" / kind
        sidecar.mkdir(parents=True)
        subprocess.run(
            [sys.executable, "-u", str(FINER / f"generate_{suffix}.py"), "--data-dir",
             str(input_dir), "--out-dir", str(sidecar), "--model", model],
            cwd=FINER, env=env, check=True,
        )
        entries = pq.read_table(sidecar / filename).to_pylist()
        if sorted(entry["row"] for entry in entries) != list(range(len(rows))):
            raise ValueError(f"FINER {kind} sidecar has missing or duplicate row indices.")
        for entry in entries:
            results[entry["row"]][kind] = {"phrase": entry[field]}
        metadata[kind] = {
            "model": options.model, "model_revision": Path(model).name,
            "max_new_tokens": options.max_new_tokens, "temperature": options.temperature,
            "top_p": options.top_p, "inference_dtype": options.inference_dtype,
        }
    return results, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caption-bank", type=Path, default=DEFAULT_CAPTION_BANK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, help="Maximum images per role.")
    subset.add_argument("--selection", type=Path, help="JSONL containing explicit caption indices.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")

    rows, images = read_captions(args.caption_bank, args.limit, args.selection)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory) / "result"
        work.mkdir()
        concepts, tasks = extract(rows, work)
        for ((role, image, _), _), concept in zip(rows, concepts, strict=True):
            images[role][image]["concepts"].append(concept)
        for role, bank in images.items():
            with (work / f"{role}.jsonl").open("w", encoding="utf-8") as stream:
                for image in bank.values():
                    if image["concepts"]:
                        stream.write(json.dumps(image, ensure_ascii=False) + "\n")
        manifest = {
            "finer_commit": json.loads((FINER / "UPSTREAM.json").read_text(encoding="utf-8"))["commit"],
            "backend": "vLLM", "vllm_version": version("vllm"), "captions": len(rows), "tasks": tasks,
        }
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        work.rename(output)
    print(f"Saved {len(rows)} captions with three FINER phrases each to {output}")


if __name__ == "__main__":
    main()
