"""Resume only E1 evaluation after dependency repair; retain all attack endpoints."""
from pathlib import Path
import fcntl,importlib.util,json,os,subprocess,sys

ROOT=Path('/marimo/osrt_ablation_20261201')
lock=(ROOT/'evaluation_recovery.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
spec=importlib.util.spec_from_file_location('original_ablation_pipeline',ROOT/'exp1_molab_pipeline.py')
pipeline=importlib.util.module_from_spec(spec);spec.loader.exec_module(pipeline)
pipeline.frozen()
verification=json.loads((ROOT/'production_verification.json').read_text())
if verification.get('status')!='passed' or verification.get('passed') is not True:
    raise RuntimeError('Existing production verification required; no attack will be rerun')
pipeline.private_env()
if not os.getenv('OPENAI_API_KEY'):raise RuntimeError('Evaluation credential missing')
pipeline.state('caption_evaluate',status='running',recovery='Dependency repair; evaluation only, all20 attack endpoints reused')
queue_log=(ROOT/'exp2_queue.log').open('a')
queue=subprocess.Popen([sys.executable,'-u',str(ROOT/'exp2_molab_queue.py')],stdout=queue_log,stderr=subprocess.STDOUT,start_new_session=True)
pipeline.state('caption_evaluate',status='running',exp2_queue_pid=queue.pid,recovery='Evaluation only')
code=ROOT/'code_exp1'
command=[sys.executable,'-u',str(code/'evaluation.py'),'--molab','--allow-downloads',
    '--protocol',str(code/'vendor/eval_protocol_v32.py'),'--attack-index',str(ROOT/'production/attack_index.json'),
    '--output-dir',str(ROOT/'evaluation'),'--expected-pairs','20','--expected-steps','300',
    '--config-ids','E1_OSRT_no_OT','--skip-clean-controls',
    '--baseline-archive','/marimo/S2PA_OSRT10_released_local_ot_vs_a_n50_results.zip',
    '--reference-cache-root','/marimo/osrt_fg_v2_anchor_grounded_n20/evaluation']
result=subprocess.run(command,cwd=code,check=False)
if result.returncode:
    pipeline.state('failed',status='failed',returncode=result.returncode,error='Evaluation recovery failed; completed attack retained')
    raise SystemExit(result.returncode)
pipeline.state('complete',status='complete',recovery='Evaluation only completed, attack unchanged')
