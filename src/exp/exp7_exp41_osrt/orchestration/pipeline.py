"""MoLab-only reviewed E7/E41 run orchestration. No attack math is defined here."""
from pathlib import Path
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import re
import pickle
from zipfile import ZipFile
from io import BytesIO

ROOT = Path("/marimo/osrt_exp7_exp41_n20_20261202")
CODE = ROOT / "code"
ARMS = ("E7_OSRT_full_frame_gradient", "E41_OSRT_crop_multi_resolution")
FIXED = ROOT / "fixed_e1_evaluation_cache"
ENV = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}
ATTEMPT_ID = os.environ.get("E741_ATTEMPT_ID", str(time.time_ns()))
if not re.fullmatch(r"[0-9]{10,24}", ATTEMPT_ID):
    raise ValueError("Invalid attempt ID")
ATTEMPT = ROOT / "attempts" / ATTEMPT_ID

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)

def state(stage, **fields):
    value = dict(stage=stage, pid=os.getpid(), checked_utc=datetime.now(timezone.utc).isoformat(), **fields)
    write(ROOT / "pipeline_status.json", value)
    print(json.dumps(value), flush=True)

def frozen():
    manifest = json.loads((CODE / "BUNDLE_SHA256.json").read_text())
    for name, expected in manifest.items():
        path = CODE / name
        if not path.resolve().is_relative_to(CODE.resolve()):
            raise ValueError("Frozen path escaped")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen member changed: " + name)

def attack(arm, output, pairs, steps):
    return [sys.executable, "-u", str(CODE / "attack.py"), "--molab", "--allow-downloads",
            "--input-zip", "/marimo/dev100_clean_inputs.zip",
            "--caption-bank", "/marimo/eda_h57_llava_dev100_caption_bank.json",
            "--config-id", arm, "--output-dir", str(output), "--pairs", *map(str, pairs),
            "--steps", str(steps)]

def spawn(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stream = log_path.open("a")
    try:
        return subprocess.Popen(command, cwd=CODE, env=ENV, stdout=stream, stderr=subprocess.STDOUT)
    finally:
        stream.close()

def wait_owned(processes, resource_report=None):
    samples = []
    try:
        while True:
            codes = [p.poll() for p in processes]
            if any(code is not None and code != 0 for code in codes):
                raise RuntimeError("Owned worker failed; completed artifacts retained")
            if all(code is not None for code in codes):
                break
            if resource_report is not None:
                mem = {line.split(":")[0]: int(line.split()[1])
                       for line in Path("/proc/meminfo").read_text().splitlines()
                       if line.startswith(("MemAvailable:", "MemTotal:"))}
                used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                       "--format=csv,noheader,nounits"], capture_output=True, text=True)
                gpu = [int(x.strip()) for x in used.stdout.strip().split(",")] if used.returncode == 0 else None
                samples.append(dict(checked_utc=datetime.now(timezone.utc).isoformat(),
                                    host_mem_available_kib=mem.get("MemAvailable"), gpu_mib=gpu))
            time.sleep(1)
    except BaseException:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        raise
    if resource_report is not None:
        write(resource_report, samples)
    return samples

def verify(output, pairs, steps, report):
    frozen()
    subprocess.run([sys.executable, str(CODE / "verify_run.py"), "--output-dir", str(output),
                    "--pairs", *map(str, pairs), "--steps", str(steps), "--summary", str(report)],
                   cwd=CODE, env=ENV, check=True)
    value = json.loads(report.read_text())
    if value.get("passed") is not True or value.get("status") != "passed":
        raise RuntimeError("Strict artifact verifier rejected " + str(output))

def private_environment():
    for path in (Path("/marimo/.env"), Path("/marimo/.env_1")):
        if path.is_file():
            for line in path.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.removeprefix("export ").split("=", 1)
                    if key.strip() in ("OPENAI_API_KEY", "OPEN_API_KEY", "OPENAI_BASE_URL", "OPEN_API_BASE"):
                        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    for old, new in (("OPEN_API_KEY", "OPENAI_API_KEY"), ("OPEN_API_BASE", "OPENAI_BASE_URL")):
        if not os.getenv(new) and os.getenv(old):
            os.environ[new] = os.environ[old]
    ENV.update({key: os.environ[key] for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL") if key in os.environ})

def main():
    if sys.platform != "linux" or not Path("/marimo").is_dir():
        raise RuntimeError("Model-backed execution is MoLab only")
    ROOT.mkdir(exist_ok=True)
    lock = (ROOT / "pipeline.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    frozen()
    write(ROOT / "active_attempt.json", dict(attempt_id=ATTEMPT_ID,
          code_manifest_sha256=hashlib.sha256((CODE / "BUNDLE_SHA256.json").read_bytes()).hexdigest()))
    for arm in ARMS:
        output = ATTEMPT / "smoke" / arm
        proc = spawn(attack(arm, output, [0, 1], 3), ATTEMPT / "smoke" / (arm + ".log"))
        state("smoke", status="running", arm=arm, pairs=[0, 1], steps=3, worker_pids=[proc.pid])
        wait_owned([proc])
        verify(output, [0, 1], 3, ATTEMPT / "smoke" / (arm + "_verification.json"))
    state("benchmark", status="running")
    processes = [spawn(attack(arm, ATTEMPT / "benchmark" / arm, [0, 1], 3),
                       ATTEMPT / "benchmark" / (arm + ".log")) for arm in ARMS]
    samples = wait_owned(processes, ATTEMPT / "benchmark_resources.json")
    for arm in ARMS:
        verify(ATTEMPT / "benchmark" / arm, [0, 1], 3, ATTEMPT / "benchmark" / (arm + "_verification.json"))
    elapsed = lambda folder: sum(row["elapsed_seconds"] for row in json.loads((folder / "attack_index.json").read_text())["runs"])
    serial_seconds = sum(elapsed(ATTEMPT / "smoke" / arm) for arm in ARMS)
    parallel_seconds = [elapsed(ATTEMPT / "benchmark" / arm) for arm in ARMS]
    speedup = serial_seconds / max(parallel_seconds)
    min_available = min(s["host_mem_available_kib"] for s in samples)
    max_gpu_fraction = max(s["gpu_mib"][0] / s["gpu_mib"][1] for s in samples if s["gpu_mib"])
    workers = 2 if speedup > 1.05 and min_available > 3 * 1024 ** 2 and max_gpu_fraction < .9 else 1
    write(ROOT / "throughput_benchmark.json", dict(attempt_id=ATTEMPT_ID, serial_optimization_seconds=serial_seconds,
          parallel_optimization_seconds=parallel_seconds, speedup=speedup, workers=workers,
          min_host_available_gib=min_available / 1024 ** 2, max_gpu_fraction=max_gpu_fraction,
          workload="Both arms, pairs0/1, three steps each; excludes checkpoint loading; exploratory short benchmark",
          threads_per_worker=2))
    state("wait_persistence_gate", status="running")
    deadline = time.monotonic() + 180
    gate = ROOT / "durability" / (ATTEMPT_ID + ".json")
    while not gate.is_file():
        if time.monotonic() > deadline:
            raise RuntimeError("Durable checkpoint smoke proof missing; no production started")
        time.sleep(2)
    proof = json.loads(gate.read_text())
    manifest_sha = hashlib.sha256((CODE / "BUNDLE_SHA256.json").read_bytes()).hexdigest()
    if (proof.get("passed") is not True or proof.get("verified_pairs") != 4
            or proof.get("attempt_id") != ATTEMPT_ID or proof.get("code_manifest_sha256") != manifest_sha):
        raise RuntimeError("Durability smoke proof failed")
    entries = proof.get("checkpoints", [])
    if {(r["arm"], r["pair"]) for r in entries} != {(a,p) for a in ARMS for p in (0,1)}:
        raise RuntimeError("Durability checkpoint identities differ")
    for record in entries:
        arm, pair = record["arm"], record["pair"]
        receipt_path = ATTEMPT / "smoke" / arm / arm / f"{pair:04d}" / "receipt.json"
        receipt_raw = receipt_path.read_bytes()
        receipt = json.loads(receipt_raw)
        if (record["receipt_sha256"] != hashlib.sha256(receipt_raw).hexdigest()
                or record["fingerprint"] != receipt["fingerprint"]
                or record["adv_sha256"] != receipt["adv_sha256"]):
            raise RuntimeError("Durability receipt/fingerprint identity differs")
        cache_path = Path(record["cache_pickle"])
        store = Path("/marimo/__marimo__/cache/e741_pair_archive_store_v1")
        if not cache_path.resolve().is_relative_to(store.resolve()):
            raise RuntimeError("Unexpected persistent pickle path")
        cache_raw = cache_path.read_bytes()
        if hashlib.sha256(cache_raw).hexdigest() != record["cache_pickle_sha256"]:
            raise RuntimeError("Persistent pickle changed")
        payload = pickle.loads(cache_raw).meta["return"]
        blob = payload["zip"]
        if (hashlib.sha256(blob).hexdigest() != record["zip_sha256"]
                or payload["receipt_sha256"] != record["receipt_sha256"]
                or payload["stage"] != "smoke_" + ATTEMPT_ID or payload["arm"] != arm or payload["pair"] != pair):
            raise RuntimeError("Restored persistent payload identity differs")
        with ZipFile(BytesIO(blob)) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Restored ZIP CRC failed")
            manifest = json.loads(archive.read("MANIFEST.json"))
            if any(hashlib.sha256(archive.read(name)).hexdigest() != digest for name,digest in manifest.items()):
                raise RuntimeError("Restored ZIP member SHA failed")
            prefix = (ATTEMPT/"smoke"/arm).relative_to(ROOT).as_posix()+"/"
            pair_prefix = prefix+arm+f"/{pair:04d}/"
            if archive.read(pair_prefix+"receipt.json") != receipt_raw:
                raise RuntimeError("Restored receipt differs from actual smoke")
            protocol = json.loads(archive.read(prefix+"protocol.json"))
            index = json.loads(archive.read(prefix+"attack_index.json"))
            entries = [r for r in index["runs"] if (r["config_id"],r["pair_id"]) == (arm,pair)]
            if (protocol.get("fingerprint") != receipt["fingerprint"] or index.get("protocol") != protocol
                    or len(entries) != 1 or entries[0]["adv_sha256"] != receipt["adv_sha256"]
                    or archive.read("code/BUNDLE_SHA256.json") != (CODE/"BUNDLE_SHA256.json").read_bytes()
                    or hashlib.sha256(archive.read(pair_prefix+"adv.png")).hexdigest() != receipt["adv_sha256"]):
                raise RuntimeError("Restored scientific artifact identities differ")
    jobs = []
    if workers == 2:
        for arm in ARMS:
            frozen()
            jobs.append((arm, spawn(attack(arm, ROOT / "production" / arm, list(range(20)), 300),
                                   ROOT / "production" / (arm + ".log"))))
        state("attack", status="running", arms=list(ARMS), workers=2,
              worker_pids={arm: p.pid for arm, p in jobs}, expected_completed_pairs=40)
        wait_owned([p for _, p in jobs])
        for arm, _ in jobs:
            verify(ROOT / "production" / arm, list(range(20)), 300,
                   ROOT / "production" / (arm + "_verification.json"))
    else:
        for arm in ARMS:
            frozen()
            proc = spawn(attack(arm, ROOT / "production" / arm, list(range(20)), 300),
                         ROOT / "production" / (arm + ".log"))
            state("attack", status="running", arm=arm, workers=1,
                  worker_pids={arm: proc.pid}, expected_completed_pairs=40)
            wait_owned([proc])
            verify(ROOT / "production" / arm, list(range(20)), 300,
                   ROOT / "production" / (arm + "_verification.json"))
    private_environment()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Evaluation credential missing; completed attacks retained")
    for arm in ARMS:
        frozen()
        output = ROOT / "evaluation" / arm
        command = [sys.executable, "-u", str(CODE / "evaluation.py"), "--molab", "--allow-downloads",
                   "--protocol", str(CODE / "vendor/eval_protocol_v32.py"),
                   "--attack-index", str(ROOT / "production" / arm / "attack_index.json"),
                   "--output-dir", str(output), "--expected-pairs", "20", "--expected-steps", "300",
                   "--config-ids", arm, "--skip-clean-controls",
                   "--baseline-archive", "/marimo/S2PA_OSRT10_released_local_ot_vs_a_n50_results.zip",
                   "--reference-cache-root", str(FIXED), "--fixed-baseline-cache-root", str(FIXED)]
        proc = spawn(command, ROOT / "evaluation" / (arm + ".log"))
        state("caption_evaluate", status="running", arm=arm, worker_pids={arm: proc.pid})
        wait_owned([proc])
        summary = json.loads((output / "summary.json").read_text())
        if summary.get("status") not in ("complete", "complete_requested_subset"):
            raise RuntimeError("Evaluation incomplete")
    state("complete", status="complete", finished_utc=datetime.now(timezone.utc).isoformat())

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        state("failed", status="failed", error_type=type(error).__name__, error=str(error)[:500])
        raise

