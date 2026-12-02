"""MoLab-only reviewed Experiment1: verify smoke, measure concurrency, attack, evaluate."""
from pathlib import Path
from datetime import datetime,timezone
import fcntl, hashlib, json, os, subprocess, sys, time

ROOT=Path('/marimo/osrt_ablation_20261201')
CODE=ROOT/'code_exp1'
ARM='E1_OSRT_no_OT'
PY=sys.executable

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def state(stage,**extra):
    value=dict(stage=stage,pid=os.getpid(),checked_utc=datetime.now(timezone.utc).isoformat(),**extra)
    write(ROOT/'pipeline_status.json',value);print(json.dumps(value),flush=True)

def attack(output,pairs,steps):
    return [PY,'-u',str(CODE/'attack.py'),'--molab','--allow-downloads','--input-zip','/marimo/dev100_clean_inputs.zip',
            '--caption-bank','/marimo/eda_h57_llava_dev100_caption_bank.json','--output-dir',str(output),
            '--pairs',*map(str,pairs),'--steps',str(steps)]

def verify(output,pairs,steps,name):
    report=ROOT/(name+'.json')
    subprocess.run([PY,str(CODE/'verify_run.py'),'--output-dir',str(output),'--pairs',*map(str,pairs),
        '--steps',str(steps),'--summary',str(report)],cwd=CODE,check=True)
    value=json.loads(report.read_text())
    if value.get('status')!='passed' or value.get('passed') is not True:raise RuntimeError('Verifier rejected '+name)
    return value

def frozen():
    manifest=json.loads((CODE/'BUNDLE_SHA256.json').read_text())
    for name,digest in manifest.items():
        path=CODE/name
        if not path.resolve().is_relative_to(CODE.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Frozen code changed '+name)

def private_env():
    for path in (Path('/marimo/.env'),Path('/marimo/.env_1')):
        if path.is_file():
            for line in path.read_text().splitlines():
                line=line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key,value=line.removeprefix('export ').split('=',1)
                    if key.strip() in ('OPENAI_API_KEY','OPEN_API_KEY','OPENAI_BASE_URL','OPEN_API_BASE'):
                        os.environ.setdefault(key.strip(),value.strip().strip('"').strip("'"))
    for old,new in (('OPEN_API_KEY','OPENAI_API_KEY'),('OPEN_API_BASE','OPENAI_BASE_URL')):
        if not os.getenv(new) and os.getenv(old):os.environ[new]=os.environ[old]

def main():
    if not Path('/marimo').is_dir() or sys.platform!='linux':raise RuntimeError('MoLab only')
    lock=(ROOT/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen();state('verify_smoke',status='running')
    verify(ROOT/'smoke_single',[0,1],5,'smoke_verification')
    single=json.loads((ROOT/'smoke_single/attack_index.json').read_text())
    single_seconds=sum(r['elapsed_seconds'] for r in single['runs'])
    single_rate=10/single_seconds
    state('benchmark_parallel',status='running',single_optimization_steps_per_second=single_rate)
    children=[];began=time.monotonic()
    for worker,pair in enumerate((0,1)):
        output=ROOT/f'benchmark_worker{worker}';log=(ROOT/f'benchmark_worker{worker}.log').open('a')
        proc=subprocess.Popen(attack(output,[pair],5),cwd=CODE,stdout=log,stderr=subprocess.STDOUT)
        children.append((proc,output,pair))
    for proc,output,pair in children:
        if proc.wait()!=0:raise RuntimeError('Parallel benchmark process failed; production not started')
        verify(output,[pair],5,f'benchmark_verification_{pair}')
    wall=time.monotonic()-began
    elapsed=[json.loads((out/'attack_index.json').read_text())['runs'][0]['elapsed_seconds'] for _,out,_ in children]
    parallel_optimization_rate=10/max(elapsed)
    workers=2 if parallel_optimization_rate>single_rate*1.05 else 1
    benchmark=dict(single_optimization_seconds=single_seconds,single_steps_per_second=single_rate,
        parallel_worker_optimization_seconds=elapsed,parallel_wall_seconds_including_load_verify=wall,
        parallel_steps_per_second=parallel_optimization_rate,workers=workers,
        decision='Compare optimization-only throughput, including worker contention; >5% improvement required')
    write(ROOT/'throughput_benchmark.json',benchmark)
    frozen();state('attack',status='running',benchmark=benchmark)
    outputs=[];children=[]
    for worker in range(workers):
        pairs=list(range(worker,20,workers));output=ROOT/f'production_worker{worker}'
        log=(ROOT/f'production_worker{worker}.log').open('a')
        proc=subprocess.Popen(attack(output,pairs,300),cwd=CODE,stdout=log,stderr=subprocess.STDOUT)
        children.append((proc,output,pairs));outputs.append(output)
    state('attack',status='running',workers=workers,worker_pids=[p.pid for p,_,_ in children],benchmark=benchmark)
    for proc,output,pairs in children:
        if proc.wait()!=0:raise RuntimeError('Production worker failed; completed pairs preserved')
        verify(output,pairs,300,'verification_'+output.name)
    indexes=[json.loads((output/'attack_index.json').read_text()) for output in outputs]
    protocol=indexes[0]['protocol'];runs=[]
    for index in indexes:
        if index['protocol']!=protocol:raise ValueError('Worker scientific protocols differ')
        runs.extend(index['runs'])
    if len(runs)!=20 or len({r['pair_id'] for r in runs})!=20:raise ValueError('Merged endpoints incomplete')
    merged=ROOT/'production';merged.mkdir(exist_ok=True)
    write(merged/'attack_index.json',dict(protocol=protocol,runs=sorted(runs,key=lambda r:r['pair_id'])))
    write(merged/'protocol.json',protocol)
    verify(merged,list(range(20)),300,'production_verification')
    state('caption_evaluate',status='running');private_env()
    if not os.getenv('OPENAI_API_KEY'):raise RuntimeError('Evaluation key missing; attack outputs retained')
    baseline=Path('/marimo/S2PA_OSRT10_released_local_ot_vs_a_n50_results.zip')
    command=[PY,'-u',str(CODE/'evaluation.py'),'--molab','--allow-downloads','--protocol',str(CODE/'vendor/eval_protocol_v32.py'),
        '--attack-index',str(merged/'attack_index.json'),'--output-dir',str(ROOT/'evaluation'),'--expected-pairs','20',
        '--expected-steps','300','--config-ids',ARM,'--skip-clean-controls','--baseline-archive',str(baseline)]
    references=Path('/marimo/osrt_fg_v2_anchor_grounded_n20/evaluation')
    if references.is_dir():command+=['--reference-cache-root',str(references)]
    subprocess.run(command,cwd=CODE,check=True)
    state('complete',status='complete',finished_utc=datetime.now(timezone.utc).isoformat())

if __name__=='__main__':
    try:main()
    except Exception as error:
        state('failed',status='failed',error=type(error).__name__+': '+str(error)[:500]);raise
