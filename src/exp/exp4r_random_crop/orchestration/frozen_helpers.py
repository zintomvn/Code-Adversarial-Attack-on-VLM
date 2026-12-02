"""Reviewed frozen Exp3-6 orchestration; run only in MoLab."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT=Path('/marimo/osrt_exp4_random_adv_crop_n2_20261202')
ARMS=('E3_OSRT_text_centroid','E4_OSRT_multi_resolution','E5_OSRT_identity','E6_OSRT_uniform_coverage')
CODE=ROOT/'code'

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def state(stage,**fields):
    value=dict(stage=stage,pid=os.getpid(),checked_utc=datetime.now(timezone.utc).isoformat(),**fields)
    write(ROOT/'pipeline_status.json',value);print(json.dumps(value),flush=True)

def frozen():
    for name,digest in json.loads((CODE/'BUNDLE_SHA256.json').read_text()).items():
        path=CODE/name
        if not path.resolve().is_relative_to(CODE.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Frozen member changed: '+name)

def attack(arm,output,pairs,steps):
    command=[sys.executable,'-u',str(CODE/'attack.py'),'--molab','--allow-downloads',
        '--input-zip','/marimo/dev100_clean_inputs.zip','--caption-bank','/marimo/eda_h57_llava_dev100_caption_bank.json',
        '--config-id',arm,'--output-dir',str(output),'--pairs',*map(str,pairs),'--steps',str(steps)]
    if arm.startswith('E3_'):command+=['--five-caption-bank','/marimo/fg_five_caption_bank.json']
    return command

def verify(output,pairs,steps,report):
    subprocess.run([sys.executable,str(CODE/'verify_run.py'),'--output-dir',str(output),'--pairs',*map(str,pairs),
        '--steps',str(steps),'--summary',str(report)],cwd=CODE,check=True)
    data=json.loads(report.read_text())
    if data.get('status')!='passed' or data.get('passed') is not True:
        raise RuntimeError('Artifact verifier rejected '+str(output))
    return data

def run_attack(arm,output,pairs,steps):
    output.parent.mkdir(parents=True,exist_ok=True)
    with (output.parent/(output.name+'.log')).open('a') as log:
        subprocess.run(attack(arm,output,pairs,steps),cwd=CODE,stdout=log,stderr=subprocess.STDOUT,check=True)
    verify(output,pairs,steps,output.parent/(output.name+'_verification.json'))
    return json.loads((output/'attack_index.json').read_text())

def private_environment():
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

def wait_owned(processes):
    try:
        for proc in processes:
            if proc.wait()!=0:raise RuntimeError('Owned worker failed; completed checkpoints retained')
    except BaseException:
        for proc in processes:
            if proc.poll() is None:proc.terminate()
        for proc in processes:
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        raise

def main():
    if sys.platform!='linux' or not Path('/marimo').is_dir():raise RuntimeError('MoLab only')
    ROOT.mkdir(exist_ok=True)
    lock=(ROOT/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen()
    smoke={}
    for arm in ARMS:
        state('smoke',status='running',arm=arm,steps=3,pairs=[0,1])
        smoke[arm]=run_attack(arm,ROOT/'smoke'/arm,[0,1],3)
    # Measure concurrent optimization work on the same four-arm workload.
    state('benchmark',status='running')
    processes=[]
    for worker,pair in enumerate((0,1)):
        command=[sys.executable,'-u',str(Path(__file__).resolve()),'--benchmark-worker',str(worker),'--benchmark-pair',str(pair)]
        log=(ROOT/f'benchmark_worker{worker}.log').open('a')
        processes.append(subprocess.Popen(command,cwd=CODE,stdout=log,stderr=subprocess.STDOUT))
    wait_owned(processes)
    single_seconds=sum(sum(r['elapsed_seconds'] for r in index['runs']) for index in smoke.values())
    parallel_seconds=[sum(json.loads((ROOT/'benchmark'/f'worker{w}'/arm/'attack_index.json').read_text())['runs'][0]['elapsed_seconds'] for arm in ARMS) for w in (0,1)]
    speedup=single_seconds/max(parallel_seconds)
    workers=2 if speedup>1.05 else 1
    write(ROOT/'throughput_benchmark.json',dict(single_optimization_seconds=single_seconds,parallel_worker_optimization_seconds=parallel_seconds,speedup=speedup,workers=workers,workload='All four arms, two pairs, three steps each; excludes model loading'))
    for arm in ARMS:
        frozen();state('attack',status='running',arm=arm,workers=workers)
        outputs=[];children=[]
        for worker in range(workers):
            pairs=list(range(worker,20,workers));output=ROOT/'production'/arm/f'worker{worker}';output.parent.mkdir(parents=True,exist_ok=True)
            log=(output.parent/f'worker{worker}.log').open('a')
            proc=subprocess.Popen(attack(arm,output,pairs,300),cwd=CODE,stdout=log,stderr=subprocess.STDOUT)
            children.append((proc,output,pairs));outputs.append(output)
        state('attack',status='running',arm=arm,workers=workers,worker_pids=[p.pid for p,_,_ in children])
        wait_owned([proc for proc,_,_ in children])
        for proc,output,pairs in children:
            verify(output,pairs,300,output.parent/(output.name+'_verification.json'))
        indexes=[json.loads((out/'attack_index.json').read_text()) for out in outputs]
        protocol=indexes[0]['protocol'];runs=[]
        for index in indexes:
            if index['protocol']!=protocol:raise ValueError('Worker protocols differ')
            runs+=index['runs']
        if len(runs)!=20 or len({r['pair_id'] for r in runs})!=20:raise ValueError('Incomplete merged attack')
        merged=ROOT/'production'/arm/'merged'
        write(merged/'attack_index.json',dict(protocol=protocol,runs=sorted(runs,key=lambda r:r['pair_id'])))
        write(merged/'protocol.json',protocol)
        verify(merged,list(range(20)),300,merged.parent/'production_verification.json')
    private_environment()
    if not os.getenv('OPENAI_API_KEY'):raise RuntimeError('Evaluation credential missing; attack outputs retained')
    for arm in ARMS:
        frozen();state('caption_evaluate',status='running',arm=arm)
        output=ROOT/'evaluation'/arm;output.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,'-u',str(CODE/'evaluation.py'),'--molab','--allow-downloads','--protocol',str(CODE/'vendor/eval_protocol_v32.py'),
            '--attack-index',str(ROOT/'production'/arm/'merged/attack_index.json'),'--output-dir',str(output),
            '--expected-pairs','20','--expected-steps','300','--config-ids',arm,'--skip-clean-controls',
            '--baseline-archive','/marimo/S2PA_OSRT10_released_local_ot_vs_a_n50_results.zip',
            '--reference-cache-root',str(ROOT/'fixed_e1_evaluation_cache'),
            '--fixed-baseline-cache-root',str(ROOT/'fixed_e1_evaluation_cache')]
        with (output/'evaluation.log').open('a') as log:
            subprocess.run(command,cwd=CODE,stdout=log,stderr=subprocess.STDOUT,check=True)
    state('complete',status='complete',finished_utc=datetime.now(timezone.utc).isoformat())

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark-worker',type=int);parser.add_argument('--benchmark-pair',type=int)
    args=parser.parse_args()
    if args.benchmark_worker is not None:
        if args.benchmark_worker not in (0,1) or args.benchmark_pair not in (0,1):
            raise ValueError('Invalid owned benchmark selector')
        if sys.platform!='linux' or not Path('/marimo').is_dir():raise RuntimeError('MoLab only')
        frozen()
        for arm in ARMS:run_attack(arm,ROOT/'benchmark'/f'worker{args.benchmark_worker}'/arm,[args.benchmark_pair],3)
    else:
        try:main()
        except Exception as error:
            state('failed',status='failed',error_type=type(error).__name__,error=str(error)[:600]);raise

