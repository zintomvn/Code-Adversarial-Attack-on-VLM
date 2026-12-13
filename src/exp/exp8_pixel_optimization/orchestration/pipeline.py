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

ROOT = Path("/marimo/osrt_exp8_onward_20261202")
CODE = ROOT / "code"
ARMS = ("E8_OSRT_actual_step_audit", "E9_OSRT_feasible_step_projection", "E10_OSRT_PCGrad_sign", "E11_OSRT_half_step")
FIXED = Path("/marimo/osrt_exp7_exp41_n20_20261202/fixed_e1_evaluation_cache")
ENV = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}
ATTEMPT_ID = os.environ.get("E8_ATTEMPT_ID", str(time.time_ns()))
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

def pilot_gate():
    arm=ARMS[0]
    records=[]
    trace_sha={}
    for pair in (0,1):
        path=ROOT/"production"/arm/arm/f"{pair:04d}"/"trajectory.jsonl"
        trace_sha[str(pair)]=hashlib.sha256(path.read_bytes()).hexdigest()
        rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows)!=300 or [r["step"] for r in rows]!=list(range(1,301)):
            raise ValueError("Pilot trace length/steps differ")
        records.extend(rows)
    harmed=0;probes=[];shadow=[]
    for row in records:
        bas=row["actual_step_diagnostics"]["baseline"]
        names=[name for name in ("G","O") if bas[name]["cosine"] is not None and bas[name]["cosine"]>1e-6]
        harmed+=bool(names)
        probe=row.get("finite_step_probe")
        if probe:
            for name in names:
                if probe["change"][name]>1e-5:
                    probes.append(dict(pair=row["pair_id"],step=row["step"],component=name,change=probe["change"][name]))
        if row.get("shadow_E9") is not None:
            shadow.append(dict(pair=row["pair_id"],step=row["step"],diagnostics=row["shadow_E9"]))
    passed=harmed/600>=.05 and bool(probes)
    result=dict(passed=passed,harmed_steps=harmed,total_steps=600,union_harm_fraction=harmed/600,
        qualifying_same_view_probes=probes,thresholds=dict(harm_cosine_gt=1e-6,union_fraction_ge=.05,finite_increase_gt=1e-5),
        pilot_trace_sha256=trace_sha,code_manifest_sha256=hashlib.sha256((CODE/"BUNDLE_SHA256.json").read_bytes()).hexdigest(),
        shadow_E9=shadow,expected_production_pairs=62 if passed else 22,
        selected_arms=list(ARMS[1:] if passed else ARMS[3:]),checked_utc=datetime.now(timezone.utc).isoformat())
    write(ROOT/"pilot_decision.json",result)
    return result

def wait_durability():
    state("wait_persistence_gate",status="running")
    deadline=time.monotonic()+240
    path=ROOT/"durability"/(ATTEMPT_ID+".json")
    while not path.is_file():
        if time.monotonic()>deadline:raise RuntimeError("Checkpoint restore gate missing; production not released")
        time.sleep(2)
    proof=json.loads(path.read_text())
    manifest_sha=hashlib.sha256((CODE/"BUNDLE_SHA256.json").read_bytes()).hexdigest()
    if (proof.get("passed") is not True or proof.get("verified_pairs")!=8 or proof.get("attempt_id")!=ATTEMPT_ID
        or proof.get("code_manifest_sha256")!=manifest_sha or {(r["arm"],r["pair"]) for r in proof["checkpoints"]}!={(a,p) for a in ARMS for p in (0,1)}):
        raise ValueError("Durability gate identity mismatch")
    store=Path("/marimo/__marimo__/cache/e8_pair_archive_store_v1").resolve()
    for r in proof["checkpoints"]:
        p=Path(r["cache_pickle"])
        if not p.resolve().is_relative_to(store):raise ValueError("Cache path escaped")
        raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=r["cache_pickle_sha256"]:raise ValueError("Cache pickle changed")
        payload=pickle.loads(raw).meta["return"]
        if (payload["stage"]!="smoke_"+ATTEMPT_ID or payload["arm"]!=r["arm"] or payload["pair"]!=r["pair"]
            or payload["receipt_sha256"]!=r["receipt_sha256"] or hashlib.sha256(payload["zip"]).hexdigest()!=r["zip_sha256"]):
            raise ValueError("Restored cache identities differ")
        arm,pair=r["arm"],r["pair"]
        run=ATTEMPT/"smoke"/arm
        receipt=(run/arm/f"{pair:04d}/receipt.json").read_bytes()
        if hashlib.sha256(receipt).hexdigest()!=r["receipt_sha256"]:raise ValueError("Live smoke receipt differs")
        with ZipFile(BytesIO(payload["zip"])) as z:
            if z.testzip() is not None:raise ValueError("Restored ZIP CRC failed")
            manifest=json.loads(z.read("MANIFEST.json"))
            if any(hashlib.sha256(z.read(n)).hexdigest()!=d for n,d in manifest.items()):raise ValueError("Restored member SHA failed")
            prefix=run.relative_to(ROOT).as_posix()+"/"
            receipt_value=json.loads(receipt)
            protocol=json.loads(z.read(prefix+"protocol.json"))
            index=json.loads(z.read(prefix+"attack_index.json"))
            entries=[v for v in index["runs"] if (v["config_id"],v["pair_id"])==(arm,pair)]
            if (z.read(prefix+arm+f"/{pair:04d}/receipt.json")!=receipt or protocol["fingerprint"]!=receipt_value["fingerprint"]
                or index["protocol"]!=protocol or len(entries)!=1 or entries[0]["adv_sha256"]!=receipt_value["adv_sha256"]
                or z.read("code/BUNDLE_SHA256.json")!=(CODE/"BUNDLE_SHA256.json").read_bytes()
                or hashlib.sha256(z.read(prefix+arm+f"/{pair:04d}/adv.png")).hexdigest()!=receipt_value["adv_sha256"]):
                raise ValueError("Restored scientific identity differs")

def run_attack(arm,pairs,steps,stage):
    frozen()
    output=ROOT/stage/arm
    process=spawn(attack(arm,output,pairs,steps),ROOT/stage/(arm+".log"))
    state(stage,status="running",arm=arm,worker_pids={arm:process.pid},pairs=pairs,steps=steps)
    wait_owned([process])
    verify(output,pairs,steps,ROOT/stage/(arm+"_verification.json"))

def main():
    if sys.platform!="linux" or not Path("/marimo").is_dir():raise RuntimeError("MoLab only")
    ROOT.mkdir(exist_ok=True)
    lock=(ROOT/"pipeline.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen()
    write(ROOT/"active_attempt.json",dict(attempt_id=ATTEMPT_ID,code_manifest_sha256=hashlib.sha256((CODE/"BUNDLE_SHA256.json").read_bytes()).hexdigest()))
    for arm in ARMS:
        output=ATTEMPT/"smoke"/arm
        proc=spawn(attack(arm,output,[0,1],3),ATTEMPT/"smoke"/(arm+".log"))
        state("smoke",status="running",arm=arm,worker_pids={arm:proc.pid})
        wait_owned([proc])
        verify(output,[0,1],3,ATTEMPT/"smoke"/(arm+"_verification.json"))
    wait_durability()
    run_attack(ARMS[0],[0,1],300,"production")
    decision=pilot_gate()
    if decision["passed"]:
        state("wait_pilot_review",status="running",decision=decision)
        approval=ROOT/"pilot_review_release.json"
        deadline=time.monotonic()+3600
        while not approval.is_file():
            if time.monotonic()>deadline:raise RuntimeError("Pilot research review release not supplied; artifacts retained")
            time.sleep(5)
        review=json.loads(approval.read_text())
        if (review.get("approved") is not True or review.get("pilot_trace_sha256")!=decision["pilot_trace_sha256"]
            or review.get("code_manifest_sha256")!=decision["code_manifest_sha256"]):
            raise ValueError("Pilot review release identity differs")
    selected=decision["selected_arms"]
    for arm in selected:run_attack(arm,list(range(20)),300,"production")
    private_environment()
    if not os.getenv("OPENAI_API_KEY"):raise RuntimeError("Evaluation credential unavailable; attacks retained")
    for arm in [ARMS[0]]+selected:
        frozen()
        output=ROOT/"evaluation"/arm
        n=2 if arm==ARMS[0] else 20
        command=[sys.executable,"-u",str(CODE/"evaluation.py"),"--molab","--allow-downloads",
            "--protocol",str(CODE/"vendor/eval_protocol_v32.py"),"--attack-index",str(ROOT/"production"/arm/"attack_index.json"),
            "--output-dir",str(output),"--expected-pairs",str(n),"--expected-steps","300","--config-ids",arm,
            "--skip-clean-controls","--baseline-archive","/marimo/S2PA_OSRT10_released_local_ot_vs_a_n50_results.zip",
            "--reference-cache-root",str(FIXED),"--fixed-baseline-cache-root",str(FIXED)]
        proc=spawn(command,ROOT/"evaluation"/(arm+".log"))
        state("caption_evaluate",status="running",arm=arm,worker_pids={arm:proc.pid})
        wait_owned([proc])
        if json.loads((output/"summary.json").read_text()).get("status") not in ("complete","complete_requested_subset"):
            raise RuntimeError("Evaluation incomplete")
    state("complete",status="complete",selected_arms=selected,finished_utc=datetime.now(timezone.utc).isoformat())

if __name__=="__main__":
    try:main()
    except Exception as error:
        state("failed",status="failed",error_type=type(error).__name__,error=str(error)[:500])
        raise


