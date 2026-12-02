from pathlib import Path
from datetime import datetime,timezone
import importlib.util,json,os,sys,subprocess,fcntl,hashlib
ROOT=Path("/marimo/osrt_exp4_rerun2_20261202")
OLD=Path("/marimo/osrt_exp3_6_20261201")
ARM="E4_OSRT_multi_resolution"
spec=importlib.util.spec_from_file_location("exp4_frozen_orchestration",OLD/"molab_pipeline.py")
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
def state(stage,**extra):
    value=dict(stage=stage,pid=os.getpid(),checked_utc=datetime.now(timezone.utc).isoformat(),**extra)
    helper.write(ROOT/"pipeline_status.json",value);print(json.dumps(value),flush=True)
def main():
    if sys.platform!="linux" or not Path("/marimo").is_dir():raise RuntimeError("MoLab only")
    ROOT.mkdir(exist_ok=True)
    lock=(ROOT/"pipeline.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    helper.frozen()
    output=ROOT/"attack"
    command=helper.attack(ARM,output,[0,1],300)
    with (ROOT/"attack.log").open("a") as log:
        child=subprocess.Popen(command,cwd=helper.CODE,stdout=log,stderr=subprocess.STDOUT)
        state("attack",status="running",arm=ARM,pairs=[0,1],steps=300,worker_pid=child.pid)
        helper.wait_owned([child])
    helper.verify(output,[0,1],300,ROOT/"attack_verification.json")
    same={}
    for pair in (0,1):
        name=f"{pair:04d}"
        old=OLD/"production"/ARM/"worker0"/ARM/name/"adv.png"
        new=output/ARM/name/"adv.png"
        same[name]=dict(old_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),new_sha256=hashlib.sha256(new.read_bytes()).hexdigest())
        same[name]["identical"]=same[name]["old_sha256"]==same[name]["new_sha256"]
    helper.write(ROOT/"repeatability.json",same)
    helper.frozen();helper.private_environment()
    evaluation=ROOT/"evaluation";evaluation.mkdir(exist_ok=True)
    command=[sys.executable,"-u",str(helper.CODE/"evaluation.py"),"--molab","--allow-downloads","--protocol",str(helper.CODE/"vendor/eval_protocol_v32.py"),"--attack-index",str(output/"attack_index.json"),"--output-dir",str(evaluation),"--expected-pairs","2","--expected-steps","300","--config-ids",ARM,"--skip-clean-controls","--baseline-archive","/marimo/S2PA_OSRT10_released_local_ot_vs_a_n50_results.zip","--reference-cache-root",str(OLD/"fixed_e1_evaluation_cache"),"--fixed-baseline-cache-root",str(OLD/"fixed_e1_evaluation_cache")]
    with (ROOT/"evaluation.log").open("a") as log:
        child=subprocess.Popen(command,cwd=helper.CODE,stdout=log,stderr=subprocess.STDOUT)
        state("caption_evaluate",status="running",arm=ARM,worker_pid=child.pid)
        helper.wait_owned([child])
    summary=json.loads((evaluation/"summary.json").read_text())
    if summary.get("status")!="complete_requested_subset":raise RuntimeError("Two-pair evaluation incomplete")
    state("complete",status="complete",finished_utc=datetime.now(timezone.utc).isoformat())
if __name__=="__main__":
    try:main()
    except Exception as error:
        state("failed",status="failed",error_type=type(error).__name__,error=str(error)[:500]);raise

