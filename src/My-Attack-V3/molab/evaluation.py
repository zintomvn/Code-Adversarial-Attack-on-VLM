"""Caption and judge stages; attack code is never imported or modified here."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import mimetypes
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from workflow import completed_pairs, digest, freeze_config, read_json, sha, write_json


def configure_api_credentials(config, code_dir=None):
    """Use the user's project key file when the notebook did not supply an env key."""
    if os.environ.get("OPENAI_API_KEY"):
        return
    root = Path(code_dir or config.get("credential_code_dir") or Path(__file__).resolve().parents[1])
    secret_file = root.parent / ".env"
    if secret_file.is_file():
        from dotenv import dotenv_values
        key = dotenv_values(secret_file).get("OPENAI_API_KEY")
        if isinstance(key, str) and key.strip():
            os.environ["OPENAI_API_KEY"] = key.strip()
            return
    path = root / "api_keys.json"
    if not path.is_file():
        return
    keys = read_json(path)
    names = ["OPENAI_API_KEY", config["evaluation"]["judge_model"]]
    names.extend(row["model_id"] for row in config["evaluation"]["models"].values()
                 if row["provider"] == "openai")
    # Existing My-Attack-V3 stores its OpenAI credential under the default judge name.
    names.append("gpt-4o-mini")
    for name in names:
        key = keys.get(name)
        if isinstance(key, str) and key.strip():
            os.environ["OPENAI_API_KEY"] = key.strip()
            return


def load_protocol(settings):
    """Supply explicit runtime settings to the preserved baseline v3.2 protocol."""
    import torch
    from tqdm.auto import tqdm
    path = Path(__file__).with_name("caption_judge_protocol.py")
    spec = importlib.util.spec_from_file_location("caption_judge_protocol", path)
    module = importlib.util.module_from_spec(spec)
    module.__dict__.update(
        Path=Path, os=os, json=json, hashlib=hashlib, random=random, time=time,
        math=math, threading=threading, mimetypes=mimetypes, gc=gc,
        datetime=datetime, timezone=timezone, SimpleNamespace=SimpleNamespace,
        torch=torch, tqdm=tqdm, RUN_PIPELINE=False, RUN_EVALUATION=False,
        TRACE_VERBOSE=False, MODEL_LOCAL_DIR=None,
        JUDGE_MODEL=settings["judge_model"], JUDGE_RPM=settings["judge_rpm"],
        JUDGE_TPM=settings["judge_tpm"], JUDGE_MAX_OUTPUT_TOKENS=100,
        JUDGE_RETRY_BACKOFF_CAP=180, JUDGE_SMOOTH_REQUESTS=False,
        JUDGE_TIMEOUT_SECONDS=45, JUDGE_MAX_ATTEMPTS=4,
        SUCCESS_THRESHOLD=settings["success_threshold"], SUCCESS_OPERATOR=">=",
    )
    spec.loader.exec_module(module)
    return module


def model_jobs(config, pairs, model):
    setting = config["evaluation"]
    caption = dict(setting["models"][model], prompt=setting["prompt"],
                   max_new_tokens=setting["max_new_tokens"], min_image_pixels=256 * 256,
                   max_image_pixels=512 * 512, attention="sdpa", timeout=90,
                   max_output_tokens=2048, reasoning_effort="minimal")
    identity = dict(caption=caption, protocol=sha(Path(__file__).with_name("caption_judge_protocol.py")))
    images, jobs = {}, []
    for pair in pairs:
        row = dict(id=pair["id"])
        for role in ("source", "target", "adversarial"):
            path = pair[role]
            key = digest(dict(identity=identity, image_sha256=sha(path)))
            images[key] = path
            row[role] = key
        jobs.append(row)
    return caption, images, jobs


def generate(config, pairs, model, protocol, directory):
    caption, images, _ = model_jobs(config, pairs, model)
    path = directory / "captions.json"
    saved = read_json(path) if path.exists() else {}
    pending = [key for key in images if saved.get(key, {}).get("status") != "ok"]
    if not pending:
        print(model, "captions already complete", flush=True)
        return
    generator = protocol.CaptionGenerator(SimpleNamespace(caption=SimpleNamespace(**caption)))
    size = config["evaluation"]["local_batch_size"]
    for start in range(0, len(pending), size):
        keys = pending[start:start + size]
        results = generator.generate_batch([images[k] for k in keys])
        for key, result in zip(keys, results, strict=True):
            saved[key] = dict(result, image_sha256=sha(images[key]))
        write_json(path, saved)
        print(model, "captions", min(start + size, len(pending)), "/", len(pending), flush=True)
    if any(saved.get(key, {}).get("status") != "ok" for key in images):
        raise RuntimeError(f"{model}: caption errors saved in {path}; rerun this stage to retry errors")


def judge(config, pairs, model, protocol, directory):
    _, _, jobs = model_jobs(config, pairs, model)
    captions = read_json(directory / "captions.json")
    keys = {row[role] for row in jobs for role in ("source", "target", "adversarial")}
    if any(captions.get(key, {}).get("status") != "ok" for key in keys):
        raise ValueError(f"{model}: finish descriptions before judging")
    path = directory / "scores.json"
    saved = read_json(path) if path.exists() else {}
    identity = dict(model=config["evaluation"]["judge_model"], temperature=0, max_tokens=100,
                    protocol=sha(Path(__file__).with_name("caption_judge_protocol.py")))
    todo = {}
    for row in jobs:
        target = captions[row["target"]]["caption"]
        adversarial = captions[row["adversarial"]]["caption"]
        key = digest(dict(judge=identity, target=target, adversarial=adversarial))
        row["score_key"] = key
        if saved.get(key, {}).get("status") != "ok":
            todo[key] = (target, adversarial)
    api_key = protocol.KaggleRuntime.secret("OPENAI_API_KEY")

    def score(item):
        key, (target, adversarial) = item
        scorer = protocol.GPTScorer(api_key, model=identity["model"])
        try:
            value = scorer.compute_similarity(target, adversarial)
            return key, dict(status="ok", score=value, target=target, adversarial=adversarial,
                             response=scorer.last_response, judge=identity)
        except Exception as exc:
            return key, dict(status="error", error=protocol.safe_error(exc))

    # Bounded requests; persist every response, including errors, for review/retry.
    with ThreadPoolExecutor(max_workers=config["evaluation"]["judge_workers"]) as pool:
        for key, result in pool.map(score, todo.items()):
            saved[key] = result
            write_json(path, saved)
    values = [saved.get(row["score_key"], {}) for row in jobs]
    valid = [row["score"] for row in values if row.get("status") == "ok"]
    complete = len(valid) == len(jobs)
    successes = sum(value >= config["evaluation"]["success_threshold"] for value in valid)
    summary = dict(model=model, expected=len(jobs), judged=len(valid), pending=len(jobs)-len(valid),
                   sample_ids=[row["id"] for row in jobs], attack_num_samples=config["attack"]["num_samples"],
                   successes=successes, complete=complete,
                   asr_percent=100 * successes / len(jobs) if complete else None,
                   judge=identity, threshold=config["evaluation"]["success_threshold"])
    write_json(directory / "summary.json", summary)
    with (directory / "per_sample.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "source", "target", "adversarial", "score", "success"])
        writer.writeheader()
        for row, result in zip(jobs, values, strict=True):
            value = result.get("score")
            writer.writerow(dict(id=row["id"], **{role: captions[row[role]]["caption"]
                for role in ("source", "target", "adversarial")}, score=value,
                success=value >= summary["threshold"] if value is not None else ""))
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if not complete:
        raise RuntimeError("Evaluation incomplete; errors are pending, not failed attacks. Rerun judge.")


def export_table(config):
    root = Path(config["attack"]["output"]) / "evaluation"
    row = {}
    for model in config["evaluation"]["models"]:
        path = root / model.replace(" ", "_") / "summary.json"
        summary = read_json(path) if path.exists() else {}
        row[model] = summary.get("asr_percent") if summary.get("complete") else "PENDING"
    with (root / "asr_comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["captions", "judge"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    freeze_config(config)
    pairs = completed_pairs(config)
    configure_api_credentials(config)
    protocol = load_protocol(config["evaluation"])
    directory = Path(config["attack"]["output"]) / "evaluation" / args.model.replace(" ", "_")
    directory.mkdir(parents=True, exist_ok=True)
    if args.stage == "captions":
        generate(config, pairs, args.model, protocol, directory)
    else:
        try:
            judge(config, pairs, args.model, protocol, directory)
        finally:
            export_table(config)


if __name__ == "__main__":
    main()
