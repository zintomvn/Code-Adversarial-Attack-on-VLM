from pathlib import Path
from datetime import datetime,timezone
import importlib.util,json,os,sys,subprocess,fcntl
ROOT=Path("/marimo/osrt_exp4_random_adv_crop_n2_20261202")
ARM="E4R_OSRT_multi_resolution_random_adv_crop"
spec=importlib.util.spec_from_file_location("e4rc_helpers",ROOT/"frozen_helpers.py")
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
def state(stage,**extra):
    value=dict(stage=stage,pid=os.getpid(),checked_utc=datetime.now(timezone.utc).isoformat(),**extra)
    helper.write(ROOT/"pipeline_status.json",value);print(json.dumps(value),flush=True)
def owned(command,stage,logname):
    with (ROOT/logname).open("a") as log:
        child=subprocess.Popen(command,cwd=helper.CODE,stdout=log,stderr=subprocess.STDOUT)
        state(stage,status="running",arm=ARM,worker_pid=child.pid)
        helper.wait_owned([child])
def main():
    if sys.platform!="linux" or not Path("/marimo").is_dir():raise RuntimeError("MoLab only")
    ROOT.mkdir(exist_ok=True);lock=(ROOT/"pipeline.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    helper.frozen()
    owned([sys.executable,"-u",str(ROOT/"preflight.py")],"preflight","preflight.log")
    helper.frozen()
    owned(helper.attack(ARM,ROOT/"smoke",[0],3),"smoke","smoke.log")
    helper.verify(ROOT/"smoke",[0],3,ROOT/"smoke_verification.json")
    helper.frozen()
    owned(helper.attack(ARM,ROOT/"attack",[0,1],300),"attack","attack.log")
    helper.verify(ROOT/"attack",[0,1],300,ROOT/"attack_verification.json")
    helper.private_environment();helper.frozen()
    evaluation=ROOT/"evaluation"
    command=[sys.executable,"-u",str(helper.CODE/"evaluation.py"),"--molab","--allow-downloads","--protocol",str(helper.CODE/"vendor/eval_protocol_v32.py"),"--attack-index",str(ROOT/"attack/attack_index.json"),"--output-dir",str(evaluation),"--expected-pairs","2","--expected-steps","300","--config-ids",ARM,"--skip-clean-controls","--baseline-archive","/marimo/S2PA_OSRT10_released_local_ot_vs_a_n50_results.zip","--reference-cache-root",str(ROOT/"fixed_e1_evaluation_cache"),"--fixed-baseline-cache-root",str(ROOT/"fixed_e1_evaluation_cache")]
    owned(command,"caption_evaluate","evaluation.log")
    summary=json.loads((evaluation/"summary.json").read_text())
    if summary.get("status")!="complete_requested_subset":raise RuntimeError("Two-pair evaluation incomplete")
    state("complete",status="complete",finished_utc=datetime.now(timezone.utc).isoformat())
if __name__=="__main__":
    try:main()
    except Exception as error:state("failed",status="failed",error_type=type(error).__name__,error=str(error)[:500]);raise

