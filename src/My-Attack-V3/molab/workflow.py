"""Small CPU-only configuration and process helpers for the Molab notebook."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def child_env():
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTHONSAFEPATH"):
        env.pop(key, None)            
    env.update(PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    return env


def run(command, cwd):
    """Stream output and propagate failure; never launch another stage implicitly."""
    command = [str(item) for item in command]
    process = subprocess.Popen(command, cwd=str(cwd), env=child_env(),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)
    try:
        for line in process.stdout:
            print(line, end='', flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdout.close()


def ensure_environment(uv, directory, cwd):
    """Repair a restored Molab venv without deleting its surviving files."""
    directory = Path(directory)
    python = directory / 'bin' / 'python'
    usable = python.is_file() and subprocess.run(
        [str(python), '-c', 'import sys; assert sys.version_info[:2] == (3, 11)'],
        env=child_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if not usable:
        run([uv, 'venv', '--python', '3.11', '--allow-existing', directory], cwd)
    if not python.is_file():
        raise RuntimeError(f'Environment creation did not produce {python}')
    return python


def validate_code_dir(directory):
    """Catch partial uploads before installing packages or launching an attack."""
    directory = Path(directory)
    required = (
        "generate_adversarial_examples_MPCAttack.py", "config_schema.py",
        "negatives.py", "utils.py", "model_lock.py", "model_revisions.json",
        "requirements.txt", "surrogates/FeatureExtractors/__init__.py",
        "molab/workflow.py", "molab/evaluation.py", "molab/caption_judge_protocol.py",
    )
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete My-Attack-V3 upload at {directory}. Missing: {', '.join(missing)}. "
            "Upload/extract the entire My-Attack-V3 directory; config_schema.py must be "
            "next to generate_adversarial_examples_MPCAttack.py. "
            "If the archive created a nested folder, update CODE_DIR to that folder."
        )


def attack_command(python, config):
    args = config["attack"]
    if args["num_samples"] < 1 or args["start_index"] < 0:
        raise ValueError("num_samples must be positive; start_index must be nonnegative")
    command = [str(python), "generate_adversarial_examples_MPCAttack.py"]
    for key, value in args.items():
        command.append("--" + key)
        command.extend(str(v) for v in (value if isinstance(value, list) else [value]))
    return command


def freeze_config(config):
    """Prevent changing experiment settings while silently keeping old results."""
    path = Path(config["attack"]["output"]) / "molab_config.json"
    if path.exists() and read_json(path) != config:
        raise ValueError("Configuration changed. Select a new output directory for this experiment.")
    write_json(path, config)
    return path


def completed_pairs(config):
    """Use the attack's own selection, hashes and completion markers, never glob PNGs."""
    from torchvision.datasets import ImageFolder

    args = config["attack"]
    source = [path for path, _ in ImageFolder(args["cle_data_path"]).samples]
    targets = [path for path, _ in ImageFolder(args["tgt_data_path"]).samples]
    source_ids = [Path(p).stem for p in source]
    target_ids = [Path(p).stem for p in targets]
    if len(set(source_ids)) != len(source_ids) or len(set(target_ids)) != len(target_ids):
        raise ValueError("Duplicate source/target IDs")
    by_id = dict(zip(target_ids, targets))
    count = args["num_samples"]
    scope_path = Path(args["output"]) / "evaluation_scope.json"
    scope = read_json(scope_path) if scope_path.is_file() else None
    if scope is not None:
        if scope.get("attack_args_sha256") != digest(args):
            raise ValueError("Evaluation scope does not match the saved attack configuration")
        count = scope["num_samples"]
        if not isinstance(count, int) or not 1 <= count <= args["num_samples"]:
            raise ValueError("Invalid evaluation cohort size")
    selected = source[args["start_index"]:args["start_index"] + count]
    if len(selected) != count:
        raise ValueError("Not enough dataset pairs")
    if scope is not None and scope.get("sample_ids") != [Path(p).stem for p in selected]:
        raise ValueError("Evaluation scope IDs differ from the exact selected cohort")
    missing = [Path(path).stem for path in selected if Path(path).stem not in by_id]
    if missing:
        raise ValueError(f"Missing target images for selected source IDs: {missing}")
    rows = []
    for source_path in selected:
        sample_id = Path(source_path).stem
        directory = Path(args["output"]) / "checkpoints" / sample_id
        if not (directory / "attack_complete.json").is_file():
            raise ValueError(f"Attack incomplete at sample {sample_id}; descriptions/evaluation are blocked")
        saved = read_json(directory / "config.json")
        expected = dict(args=args, source=source_path, target=by_id[sample_id],
                        source_sha256=sha(source_path), target_sha256=sha(by_id[sample_id]))
        if saved != expected:
            raise ValueError(f"Attack configuration/data mismatch: {sample_id}")
        complete = read_json(directory / "attack_complete.json")
        adv = Path(complete["adversarial_path"])
        if sha(adv) != complete["image_sha256"]:
            raise ValueError(f"Adversarial image hash mismatch: {sample_id}")
        rows.append(dict(id=sample_id, source=source_path, target=by_id[sample_id], adversarial=str(adv)))
    return rows
