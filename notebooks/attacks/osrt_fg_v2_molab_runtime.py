"""Thin MoLab deployment helpers for isolated OSRT-FG v2 runs.

This module never imports a model. The caller supplies the frozen bundle hash
and the exact attack command after method review.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import subprocess
import sys
from zipfile import ZipFile


ROOT = Path("/marimo/osrt_fg_v2_anchor_grounded_n20")


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def require_molab():
    if platform.system() == "Windows" or not Path("/marimo").is_dir():
        raise RuntimeError("Run this deployment helper inside MoLab")


def inventory():
    require_molab()
    packages = {}
    for package in ("torch", "torchvision", "transformers", "accelerate", "bitsandbytes",
                    "kmeans-pytorch", "torch-dct"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    processes = []
    for directory in Path("/proc").glob("[0-9]*"):
        try:
            command = (directory / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            if any(name in command for name in ("attack.py", "evaluation.py", "resume_evaluation_only.py")):
                processes.append({"pid": int(directory.name), "command": command[:600]})
        except OSError:
            continue
    cache = Path(os.getenv("HF_HOME", "/root/.cache/huggingface"))
    value = {
        "checked_utc": datetime.now(timezone.utc).isoformat(), "python": sys.executable,
        "packages": packages, "gpu": gpu.stdout.strip(), "active_processes": processes,
        "input_zip_exists": Path("/marimo/foa_n50_fixed_alignment_inputs.zip").is_file(),
        "independent_bank_exists": Path("/marimo/osrt_fg_caption_bank.json").is_file(),
        "bank_source_zip_exists": Path("/marimo/foa_n50_fixed_alignment_results.zip").is_file(),
        "hf_cache_repositories": sorted(p.name for p in (cache / "hub").glob("models--*")),
        "new_work_root": str(ROOT), "new_work_root_exists": ROOT.exists(),
    }
    print(json.dumps(value, indent=2))
    return value


def prepare(bundle, expected_sha, root=ROOT):
    require_molab()
    payload = bundle.read_bytes()
    if sha_bytes(payload) != expected_sha:
        raise ValueError("Frozen code bundle SHA mismatch")
    code = root / "code"
    with ZipFile(bundle) as archive:
        if archive.testzip() is not None:
            raise ValueError("Code bundle CRC mismatch")
        manifest = json.loads(archive.read("BUNDLE_SHA256.json"))
        for name, digest in manifest.items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                raise ValueError("Unsafe bundle member")
            data = archive.read(name)
            if sha_bytes(data) != digest:
                raise ValueError("Code member SHA mismatch: " + name)
            target = code.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(code.resolve()):
                raise ValueError("Code member escaped isolated root")
            if target.exists() and target.read_bytes() != data:
                raise ValueError("Existing code differs; use a new work root")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        (code / "BUNDLE_SHA256.json").write_bytes(archive.read("BUNDLE_SHA256.json"))
    bank = Path("/marimo/osrt_fg_caption_bank.json")
    if not bank.is_file():
        with ZipFile("/marimo/foa_n50_fixed_alignment_results.zip") as archive:
            matches = [name for name in archive.namelist() if PurePosixPath(name).name == "caption_bank.json"]
            if len(matches) != 1:
                raise ValueError("Independent caption bank is ambiguous")
            bank.write_bytes(archive.read(matches[0]))
    receipt = {"stage": "prepared", "bundle_sha256": expected_sha, "code_files": len(manifest),
               "code_root": str(code), "caption_bank_sha256": sha_bytes(bank.read_bytes()),
               "prepared_utc": datetime.now(timezone.utc).isoformat(), "production_started": False}
    atomic_json(root / "deployment_status.json", receipt)
    return receipt


def launch(command_file, root=ROOT):
    require_molab()
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "pipeline.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    command = json.loads(command_file.read_text())
    if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
        raise ValueError("Launch command must be a JSON string list")
    code = root / "code"
    if str(code / "attack.py") not in command or "--molab" not in command:
        raise ValueError("Attack must use the isolated v2 code inside MoLab")
    state = {"stage": "attack", "status": "running", "pid": os.getpid(), "command": command,
             "started_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(root / "pipeline_status.json", state)
    print(json.dumps(state), flush=True)
    result = subprocess.run(command, cwd=code, check=False)
    state.update(status="complete" if result.returncode == 0 else "failed", returncode=result.returncode,
                 finished_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(root / "pipeline_status.json", state)
    print(json.dumps(state), flush=True)
    return result.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("inventory", "prepare", "launch"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--expected-sha")
    parser.add_argument("--command-file", type=Path)
    args = parser.parse_args()
    if args.stage == "inventory":
        inventory()
    elif args.stage == "prepare":
        if not args.bundle or not args.expected_sha:
            parser.error("prepare requires --bundle and --expected-sha")
        print(json.dumps(prepare(args.bundle, args.expected_sha, args.root)))
    else:
        if not args.command_file:
            parser.error("launch requires --command-file")
        raise SystemExit(launch(args.command_file, args.root))


if __name__ == "__main__":
    main()
