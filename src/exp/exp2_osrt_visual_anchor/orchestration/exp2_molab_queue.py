"""Serialized MoLab GPU queue: reviewed E2 starts after E1 caption/evaluation finishes."""
from pathlib import Path
from datetime import datetime,timezone
import fcntl,hashlib,json,os,subprocess,sys,time

ROOT=Path('/marimo/osrt_ablation_20261201')
CODE=ROOT/'code_exp2'
RUN=ROOT/'exp2'
PY=sys.executable
ARM='E2_OSRT_visual_anchor'

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def state(stage,**extra):
    value=dict(stage=stage,pid=os.getpid(),checked_utc=datetime.now(timezone.utc).isoformat(),**extra)
    write(ROOT/'exp2_queue_status.json',value);print(json.dumps(value),flush=True)

def frozen():
    manifest=json.loads((CODE/'BUNDLE_SHA256.json').read_text())
    for name,digest in manifest.items():
        path=CODE/name
        if not path.resolve().is_relative_to(CODE.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Frozen E2 code changed '+name)

def attack(output,pairs,steps):
    return [PY,'-u',str(CODE/'attack.py'),'--molab','--allow-downloads','--input-zip','/marimo/dev100_clean_inputs.zip',
        '--caption-bank','/marimo/eda_h57_llava_dev100_caption_bank.json','--fg-caption-bank','/marimo/fg_five_caption_bank.json',
        '--output-dir',str(output),'--pairs',*map(str,pairs),'--steps',str(steps)]

def verify(output,pairs,steps,name):
    path=RUN/(name+'.json')
    subprocess.run([PY,str(CODE/'verify_run.py'),'--output-dir',str(output),'--pairs',*map(str,pairs),
        '--steps',str(steps),'--summary',str(path)],cwd=CODE,check=True)
    value=json.loads(path.read_text())
    if value.get('status')!='passed' or value.get('passed') is not True:raise ValueError('E2 verifier rejected '+name)

def run_command(stage,command):
    frozen();state(stage,status='running',command=command)
    subprocess.run(command,cwd=CODE,check=True)

def main():
    if not Path('/marimo').is_dir() or sys.platform!='linux':raise RuntimeError('MoLab only')
    lock=(ROOT/'exp2_queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen();state('waiting_for_exp1_complete',status='queued')
    while True:
        prior=json.loads((ROOT/'pipeline_status.json').read_text())
        if prior.get('status')=='complete':break
        if prior.get('status')=='failed':raise RuntimeError('E1 pipeline failed; E2 GPU queue remains unlaunched')
        time.sleep(20)
    RUN.mkdir(exist_ok=True)
    run_command('smoke',attack(RUN/'smoke',[0,1],5))
    state('verify_smoke',status='running');verify(RUN/'smoke',[0,1],5,'smoke_verification')
    run_command('attack',attack(RUN/'production',list(range(20)),300))
    state('verify_production',status='running');verify(RUN/'production',list(range(20)),300,'production_verification')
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
    if not os.getenv('OPENAI_API_KEY'):raise RuntimeError('Evaluation key missing; E2 attack retained')
    command=[PY,'-u',str(CODE/'evaluation.py'),'--molab','--allow-downloads','--protocol',str(CODE/'vendor/eval_protocol_v32.py'),
        '--attack-index',str(RUN/'production/attack_index.json'),'--output-dir',str(RUN/'evaluation'),
        '--expected-pairs','20','--expected-steps','300','--config-ids',ARM,'--skip-clean-controls',
        '--reference-cache-root',str(ROOT/'evaluation'),'--baseline-archive','/marimo/S2PA_OSRT10_released_local_ot_vs_a_n50_results.zip']
    run_command('caption_evaluate',command)
    rows={}
    for label,path in [('E1',ROOT/'evaluation/rows.json'),('E2',RUN/'evaluation/rows.json')]:
        rows[label]=json.loads(path.read_text())
    write(ROOT/'exp1_exp2_evaluation_rows.json',rows)
    state('complete',status='complete',finished_utc=datetime.now(timezone.utc).isoformat())

if __name__=='__main__':
    try:main()
    except Exception as error:
        state('failed',status='failed',error=type(error).__name__+': '+str(error)[:500]);raise
