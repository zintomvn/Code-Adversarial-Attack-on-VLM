"""MoLab-only independent support/photo/domain arms; no attack math here."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, os, subprocess, sys, time, re, pickle
from zipfile import ZipFile
from io import BytesIO
ROOT=Path('/marimo/osrt_exp22_slcg_20261204')
CODE=ROOT/'code'
ARMS=('E22A2_OSRT_projected_euclidean','E22C_OSRT_projected_profile','E22D_OSRT_slcg_audit','E22Z_OSRT_lambda_zero')
PRODUCTION=ARMS[:2]
FIXED=ROOT/'fixed_e1_evaluation_cache'
ENV={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'}
ATTEMPT_ID=os.environ.get('E22_ATTEMPT_ID',str(time.time_ns()))
if not re.fullmatch(r'[0-9]{10,24}',ATTEMPT_ID):raise ValueError('Invalid attempt')
ATTEMPT=ROOT/'attempts'/ATTEMPT_ID
EXPECTED_CODE_MANIFEST_SHA=None


def frozen():
    if hashlib.sha256((CODE/'BUNDLE_SHA256.json').read_bytes()).hexdigest()!=EXPECTED_CODE_MANIFEST_SHA:
        raise ValueError('Reviewed build manifest differs')
    for name,digest in json.loads((CODE/'BUNDLE_SHA256.json').read_text()).items():
        path=(CODE/name).resolve()
        if not path.is_relative_to(CODE.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Frozen source differs: '+name)


def evaluation_command(arm):
    if arm not in PRODUCTION:raise ValueError('No parity/geometry production evaluation')
    return [sys.executable,'-u',str(CODE/'evaluation.py'),'--molab','--allow-downloads',
        '--protocol',str(CODE/'vendor/eval_protocol_v32.py'),'--attack-index',str(ROOT/'production'/arm/'attack_index.json'),
        '--output-dir',str(ROOT/'evaluation'/arm),'--expected-pairs','20','--expected-steps','300','--config-ids',arm,
        '--skip-clean-controls','--baseline-archive','/marimo/S2PA_OSRT10_released_local_ot_vs_a_n50_results.zip',
        '--reference-cache-root',str(FIXED),'--fixed-baseline-cache-root',str(FIXED)]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def state(stage, **fields):
    value = dict(stage=stage, pid=os.getpid(), checked_utc=datetime.now(timezone.utc).isoformat(), **fields)
    write(ROOT / "pipeline_status.json", value)
    print(json.dumps(value), flush=True)


def attack(arm, output, pairs, steps):
    return [sys.executable, "-u", str(CODE / "attack.py"), "--molab", "--allow-downloads",
            "--input-zip", "/marimo/dev100_clean_inputs.zip",
            "--caption-bank", "/marimo/eda_h57_llava_dev100_caption_bank.json",
            "--config", arm, "--output-dir", str(output), "--pairs", *map(str, pairs),
            "--steps", str(steps), *( ["--diagnostic-only"] if steps==3 else ["--release-gate",str(ROOT/"production_release.json")]) ]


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
    store=Path("/marimo/__marimo__/cache/e22_pair_archive_store_v1").resolve()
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



def main():
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-receipt',type=Path,required=True)
    args=parser.parse_args()
    if sys.platform!='linux' or not Path('/marimo').is_dir():raise RuntimeError('MoLab only')
    global EXPECTED_CODE_MANIFEST_SHA
    EXPECTED_CODE_MANIFEST_SHA=json.loads(args.build_receipt.read_text())['code_manifest_sha256']
    ROOT.mkdir(exist_ok=True)
    lock=(ROOT/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen()
    write(ROOT/'active_attempt.json',dict(attempt_id=ATTEMPT_ID,code_manifest_sha256=EXPECTED_CODE_MANIFEST_SHA))
    for arm in ARMS:
        output=ATTEMPT/'smoke'/arm
        process=spawn(attack(arm,output,[0,1],3),ATTEMPT/'smoke'/(arm+'.log'))
        state('smoke',status='running',arm=arm,worker_pids={arm:process.pid})
        wait_owned([process]);verify(output,[0,1],3,ATTEMPT/'smoke'/(arm+'_verification.json'))
    wait_durability()
    gate_path=ROOT/'production_release.json'
    subprocess.run([sys.executable,str(CODE/'release_gate.py'),'--diagnostic-roots',*[str(ATTEMPT/'smoke'/arm) for arm in ARMS],'--output',str(gate_path)],cwd=CODE,env=ENV,check=True)
    gate=json.loads(gate_path.read_text())
    selected=tuple(a for a in PRODUCTION if a in gate.get('allowed_configs',[]))
    state('diagnostic_gate',status='passed',allowed_configs=list(selected))
    if selected:
        state('wait_independent_review',status='running',allowed_configs=list(selected),gate_sha256=hashlib.sha256(gate_path.read_bytes()).hexdigest())
        deadline=time.monotonic()+1800
        release_path=ROOT/'independent_pilot_release.json'
        while not release_path.is_file():
            if time.monotonic()>deadline:raise RuntimeError('Independent actual-pilot review not received; artifacts retained for continuation')
            time.sleep(2)
        release=json.loads(release_path.read_text())
        if (release.get('approved') is not True or release.get('gate_sha256')!=hashlib.sha256(gate_path.read_bytes()).hexdigest()
                or release.get('code_manifest_sha256')!=EXPECTED_CODE_MANIFEST_SHA
                or set(release.get('allowed_configs',[]))!=set(selected)):
            raise ValueError('Independent actual-pilot release identity differs')
    for arm in selected:
        frozen();output=ROOT/'production'/arm
        process=spawn(attack(arm,output,list(range(20)),300),ROOT/'production'/(arm+'.log'))
        state('production',status='running',arm=arm,worker_pids={arm:process.pid},steps=300)
        wait_owned([process]);verify(output,list(range(20)),300,ROOT/'production'/(arm+'_verification.json'))
    if not selected:
        state('complete',status='complete',selected_arms=[],reason='Neither local arm met locked materiality gate')
        return
    private_environment()
    if not os.getenv('OPENAI_API_KEY'):raise RuntimeError('Evaluation credential unavailable; attacks retained')
    for arm in selected:
        frozen();process=spawn(evaluation_command(arm),ROOT/'evaluation'/(arm+'.log'))
        state('caption_evaluate',status='running',arm=arm,worker_pids={arm:process.pid})
        wait_owned([process])
        if json.loads((ROOT/'evaluation'/arm/'summary.json').read_text()).get('status')!='complete':
            raise RuntimeError('Evaluation incomplete')
    state('complete',status='complete',selected_arms=list(selected),finished_utc=datetime.now(timezone.utc).isoformat())


if __name__=='__main__':
    try:main()
    except Exception as error:
        state('failed',status='failed',error_type=type(error).__name__,error=str(error)[:500]);raise
