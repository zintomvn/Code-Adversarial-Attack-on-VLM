"""Run the frozen FGv2 pilot in MoLab: smoke, verify, production, evaluate.

All subprocesses use the existing MoLab Python environment. This script does
not install dependencies, alter an objective, or select endpoints by judge.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_private_environment():
    for secret in (Path("/marimo/.env"), Path("/marimo/.env_1")):
        if secret.is_file():
            for line in secret.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.removeprefix("export ").split("=", 1)
                    if key.strip() in ("OPENAI_API_KEY", "OPEN_API_KEY", "OPENAI_BASE_URL", "OPEN_API_BASE"):
                        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    for old, new in (("OPEN_API_KEY", "OPENAI_API_KEY"), ("OPEN_API_BASE", "OPENAI_BASE_URL")):
        if not os.getenv(new) and os.getenv(old):
            os.environ[new] = os.environ[old]


def verify_frozen_code(code, bundle_sha):
    manifest = json.loads((code / "BUNDLE_SHA256.json").read_text())
    for name, digest in manifest.items():
        path = code / name
        if not path.resolve().is_relative_to(code.resolve()):
            raise ValueError("Frozen code member escaped isolated root")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Frozen code member changed: " + name)
    prepared = json.loads((code.parent / "deployment_status.json").read_text())
    if prepared.get("bundle_sha256") != bundle_sha:
        raise ValueError("Prepared bundle identity mismatch")
    if not (code / "verify_run.py").is_file():
        raise RuntimeError("FGv2 verifier missing; production launch is disabled")


def command_design(args):
    python = sys.executable
    code, root = args.root / "code", args.root
    common = [python, "-u", str(code / "attack.py"), "--molab", "--allow-downloads",
              "--input-zip", str(args.input_zip), "--caption-bank", str(args.caption_bank),
              "--config-ids", "FGV2_anchor"]
    smoke = root / "smoke_2pairs_5steps"
    production = root / "production"
    stages = [
        ("smoke", common + ["--output-dir", str(smoke), "--pairs", "0", "1", "--steps", "5"]),
        ("verify_smoke", [python, "-u", str(code / "verify_run.py"), "--output-dir", str(smoke),
                          "--pairs", "0", "1", "--config-ids", "FGV2_anchor", "--steps", "5",
                          "--summary", str(root / "smoke_verification.json")]),
        ("attack", common + ["--output-dir", str(production), "--steps", "300"]),
        ("verify_production", [python, "-u", str(code / "verify_run.py"), "--output-dir", str(production),
                               "--pairs", *map(str, range(20)), "--config-ids", "FGV2_anchor", "--steps", "300",
                               "--summary", str(root / "production_verification.json")]),
    ]
    if not args.attack_only:
        stages.append(("caption_evaluate", [python, "-u", str(code / "evaluation.py"), "--molab",
            "--allow-downloads", "--protocol", str(code / "vendor/eval_protocol_v32.py"),
            "--attack-index", str(production / "attack_index.json"), "--output-dir", str(root / "evaluation"),
            "--expected-steps", "300", "--config-ids", "FGV2_anchor", "--skip-clean-controls",
            "--reference-cache-root", str(args.reference_cache_root), "--baseline-archive", str(args.baseline_archive)]))
    return stages


def run(args):
    if platform.system() == "Windows" or not Path("/marimo").is_dir():
        raise RuntimeError("Pretrained FGv2 stages must run only inside MoLab")
    args.root.mkdir(parents=True, exist_ok=True)
    lock = (args.root / "pipeline.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify_frozen_code(args.root / "code", args.bundle_sha256)
    load_private_environment()
    stages = command_design(args)
    atomic_json(args.root / "command_plan.json", {"bundle_sha256": args.bundle_sha256,
        "stages": [{"stage": name, "command": command} for name, command in stages],
        "research_objective": "Improve Average Similarity and ASR over saved OSRT+LocalOT baseline images",
        "baseline_attack_regenerated": False})
    for name, command in stages:
        if name == "attack":
            smoke = json.loads((args.root / "smoke_verification.json").read_text())
            # The verifier owns scientific/gradient checks. Its exit status and
            # retained report must agree before a long model-backed production run.
            if smoke.get("status") != "passed" or smoke.get("passed") is not True:
                raise RuntimeError("Smoke verification report rejects production")
        if name == "caption_evaluate":
            if not os.getenv("OPENAI_API_KEY"):
                raise RuntimeError("Caption/evaluation credential missing; completed attack is preserved")
            if not args.baseline_archive.is_file():
                raise RuntimeError("Saved baseline image archive missing; completed attack is preserved")
        state = {"stage": name, "status": "running", "pid": os.getpid(), "command": command,
                 "started_utc": datetime.now(timezone.utc).isoformat()}
        atomic_json(args.root / "pipeline_status.json", state)
        print(json.dumps(state), flush=True)
        began = time.monotonic()
        result = subprocess.run(command, cwd=args.root / "code", check=False)
        state.update(status="complete" if result.returncode == 0 else "failed",
                     returncode=result.returncode, seconds=time.monotonic() - began,
                     finished_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(args.root / "pipeline_status.json", state)
        print(json.dumps(state), flush=True)
        if result.returncode:
            return result.returncode
    atomic_json(args.root / "pipeline_status.json", {"status": "complete",
                "finished_utc": datetime.now(timezone.utc).isoformat()})
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/marimo/osrt_fg_v2_anchor_grounded_n20"))
    parser.add_argument("--bundle-sha256", required=True)
    parser.add_argument("--input-zip", type=Path, default=Path("/marimo/foa_n50_fixed_alignment_inputs.zip"))
    parser.add_argument("--caption-bank", type=Path, default=Path("/marimo/osrt_fg_caption_bank.json"))
    parser.add_argument("--reference-cache-root", type=Path, default=Path("/marimo/osrt_fg_n20_v1/evaluation"))
    parser.add_argument("--baseline-archive", type=Path,
                        default=Path("/marimo/S2PA_OSRT10_released_local_ot_vs_a_n50_results.zip"))
    parser.add_argument("--attack-only", action="store_true")
    args = parser.parse_args()
    try:
        raise SystemExit(run(args))
    except Exception as error:
        if args.root.is_dir():
            atomic_json(args.root / "pipeline_status.json", {"status": "failed",
                "error_type": type(error).__name__, "error": str(error)[:400],
                "finished_utc": datetime.now(timezone.utc).isoformat()})
        raise


if __name__ == "__main__":
    main()
