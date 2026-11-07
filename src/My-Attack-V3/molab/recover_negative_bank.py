"""Explicit, audited repair of a failed bank using the recorded model outputs first."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from workflow import attack_command, read_json, sha, write_json


def recover(root, sample_id):
    root = Path(root).resolve()
    code = root / "code"
    sys.path.insert(0, str(code))
    import torch
    from PIL import Image
    import generate_adversarial_examples_MPCAttack as attack
    from negatives import NegativeBank, NegativeCaptionGenerator

    config = read_json(root / "molab_config.json")
    args = attack.get_args(attack_command(sys.executable, config)[2:])
    directory = root / "checkpoints" / sample_id
    if (directory / "attack_complete.json").exists() or (directory / "attack_started.json").exists():
        raise ValueError("Bank repair is only supported before attack optimization starts")
    saved = read_json(directory / "config.json")
    if saved["args"] != vars(args):
        raise ValueError("Failed sample configuration differs from this experiment")
    for role in ("source", "target"):
        if sha(saved[role]) != saved[role + "_sha256"]:
            raise ValueError("Source/target bytes changed")
    provenance = read_json(directory / "bank_provenance.json")
    if not provenance.get("error"):
        raise ValueError("No recorded failed bank to recover")
    files = sorted((directory / "bank_generations").glob("call_*.json"))
    records = [read_json(path) for path in files]
    if not records or any(row.get("state") != "COMPLETE" for row in records):
        raise ValueError("A model call is incomplete; do not reroll it")
    recovery = directory / "bank_recoveries" / "reconstruction_fix_001"
    if recovery.exists():
        raise ValueError("Recovery evidence already exists; inspect it before another attempt")
    recovery.mkdir(parents=True)
    shutil.copyfile(directory / "bank_provenance.json", recovery / "original_failed_provenance.json")
    write_json(recovery / "original_calls.json", [{"path": str(p), "sha256": sha(p)} for p in files])
    image = Image.open(directory / "source.png").convert("RGB")
    image_hash = hashlib.sha256(image.tobytes()).hexdigest()
    if any(row.get("image_sha256") not in (None, image_hash) for row in records):
        raise ValueError("Recorded model calls belong to another source image")
    minimum_replay = len(provenance["caption_attempts"]) + len(provenance["object_attempts"])
    seed = attack.sample_seed(args.seed, saved["source"])
    device = torch.device(args.device)
    devices = [device.index or 0] if device.type == "cuda" else []
    audit = dict(original_error=provenance["error"], original_model_calls=len(records),
                 replayed_calls=[], new_model_calls=0, source_sha256=saved["source_sha256"],
                 generator_source_sha256=sha(code / "negatives.py"))
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        generator = NegativeCaptionGenerator(args.negative_model, recovery / "new_generations",
            max_calls=args.caption_attempts + args.num_negatives * (1 + args.negative_retries) - len(records),
            device=args.device)
        original_generate = generator._generate
        cursor = 0
        replay_finished = False

        def replay_or_generate(prompt, image=None, sample=False, max_new_tokens=80):
            nonlocal cursor, replay_finished
            settings = dict(do_sample=sample, max_new_tokens=max_new_tokens, num_beams=1)
            if sample:
                settings.update(temperature=.8, top_p=.9)
            image_sha = hashlib.sha256(image.tobytes()).hexdigest() if image is not None else None
            if not replay_finished and cursor < len(records):
                previous = records[cursor]
                matches = (previous["prompt"] == prompt and previous["settings"] == settings
                           and previous["image_sha256"] == image_sha)
                if matches:
                    torch.set_rng_state(torch.tensor(previous["cpu_rng_after"], dtype=torch.uint8))
                    if device.type == "cuda":
                        torch.cuda.set_rng_state(torch.tensor(previous["cuda_rng_after"], dtype=torch.uint8), device)
                    audit["replayed_calls"].append(str(files[cursor]))
                    cursor += 1
                    return previous["text"]
                if cursor < minimum_replay:
                    raise ValueError("Saved source-caption/object prompt changed; no resampling allowed")
            replay_finished = True
            if sample:
                raise ValueError("Recovery must reuse all recorded source-caption sampling")
            return original_generate(prompt, image=image, sample=sample, max_new_tokens=max_new_tokens)

        generator._generate = replay_or_generate
        builder = NegativeBank(generator, seed=seed, k=args.num_negatives,
                               caption_attempts=args.caption_attempts, negative_retries=args.negative_retries)
        try:
            bank = builder.create(image)
            expected_source = [row["raw_output"].strip() for row in provenance["caption_attempts"] if row["accepted"]]
            if bank["source_captions"] != expected_source:
                raise ValueError("Recovery changed the recorded source captions")
            if [(row["caption"], row["phrase"]) for row in bank["source_objects"]] != [
                    (row["caption"], row["phrase"]) for row in provenance["object_attempts"]]:
                raise ValueError("Recovery changed the recorded extracted objects")
            pixels = attack.to_tensor(image).unsqueeze(0)
            bank["identity"] = attack.negative_bank_identity(args, pixels, saved["source"], saved["target"], seed)
            audit.update(new_model_calls=generator.calls, source_captions_unchanged=True,
                         object_extraction_unchanged=True, recovered_negatives=len(bank["negative_captions"]))
            bank["provenance"]["recovery"] = audit
            write_json(directory / "negative_bank.json", bank)
            write_json(directory / "bank_provenance.json", bank["provenance"])
            print("NEGATIVE_BANK_RECOVERED", sample_id, json.dumps(audit), flush=True)
        finally:
            audit["new_model_calls"] = generator.calls
            write_json(recovery / "recovery_audit.json", audit)
            write_json(recovery / "recovered_provenance.json", builder.provenance)
            generator.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--sample_id", required=True)
    args = parser.parse_args()
    recover(args.root, args.sample_id)
