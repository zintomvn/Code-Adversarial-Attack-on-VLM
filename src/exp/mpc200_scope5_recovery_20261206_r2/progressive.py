"""Matched progressive panels; scientific attack protocols remain full MPC200."""
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

METHODS = ('mpc','local_ot','exp1','exp16','cg1_a')
MODELS = ('qwen3_vl','internvl','gpt5')
MILESTONES = (20,50,100,200)


def subset_index(index, pair_ids):
    if pair_ids != list(range(len(pair_ids))) or len(pair_ids) not in MILESTONES:
        raise ValueError('Progressive panels require a locked first-N milestone')
    protocol = index.get('protocol',{})
    if protocol.get('steps') != 300 or not protocol.get('fingerprint'):
        raise ValueError('Require unchanged full attack protocol and 300-step endpoints')
    selected=[];seen=set();configs={r['config_id'] for r in index['runs']}
    for row in index['runs']:
        if row['pair_id'] not in pair_ids:continue
        key=row['config_id'],row['pair_id']
        if key in seen or row.get('status')!='complete':
            raise ValueError('Duplicate/incomplete progressive attack')
        seen.add(key);selected.append(row)
    if seen != {(c,p) for c in configs for p in pair_ids} or not configs:
        raise ValueError('Missing pair in matched progressive attack')
    result=copy.deepcopy(index)
    result['runs']=sorted(copy.deepcopy(selected),key=lambda r:(r['config_id'],r['pair_id']))
    return result


def build_panel_report(rows_by_method, expected_n):
    if expected_n not in MILESTONES:
        raise ValueError('Unexpected progressive milestone')
    required=set(range(expected_n));groups={};records=[]
    for method in METHODS:
        scores={model:{} for model in MODELS}
        for row in rows_by_method.get(method,[]):
            if row.get('kind')!='adversarial' or row['pair_id'] not in required:continue
            model=row['model'];pid=row['pair_id'];score=row['score']
            if model not in MODELS or pid in scores[model]:
                raise ValueError('Duplicate/unknown model in progressive scores')
            if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1:
                raise ValueError('Invalid progressive score')
            scores[model][pid]=float(score)
        complete=all(set(v)==required for v in scores.values())
        models={};all_scores=[]
        for model,values in scores.items():
            groups[method,model]=set(values);all_scores.extend(values.values())
            models[model]=dict(n=len(values),mean_score=statistics.fmean(values.values()) if values else None,
                               asr_ge_05=statistics.fmean(x>=.5 for x in values.values()) if values else None)
        records.append(dict(method=method,status='complete' if complete else 'incomplete',n_scores=len(all_scores),
                            mean_score=statistics.fmean(all_scores) if complete else None,
                            asr_ge_05=statistics.fmean(x>=.5 for x in all_scores) if complete else None,models=models))
    common=set.intersection(*groups.values())
    return dict(status='complete' if all(r['status']=='complete' for r in records) else 'incomplete',
                expected_pairs=expected_n,pair_ids=list(range(expected_n)),common_pair_ids=sorted(common),
                expected_methods=list(METHODS),expected_scores=expected_n*len(MODELS)*len(METHODS),
                panel='locked first ordinal prefix of original MPC200 order',
                interpretation='provisional' if expected_n<200 else 'full requested cohort',methods=records)


def index_path(root,method):
    return root/'cohort/mpc_attack_index.json' if method=='mpc' else root/'attacks'/method/'attack_index.json'


def completed_pairs(root,method):
    path=index_path(root,method)
    if not path.exists():return set()
    result=set()
    for row in json.loads(path.read_text())['runs']:
        if row.get('status')!='complete':continue
        receipt=json.loads(Path(row['receipt_path']).read_text())
        if receipt.get('status')!='complete' or receipt.get('steps')!=300:
            raise ValueError('Completed index contains nonfinal endpoint')
        if hashlib.sha256(Path(row['adversarial_path']).read_bytes()).hexdigest()!=receipt['adv_sha256']:
            raise ValueError('Completed adversarial artifact changed')
        result.add(row['pair_id'])
    return result


def cg1_pair(root,pid):
    from attack_pipeline import command,run_job,write
    job=root/'jobs'/f'production_cg1_a_{pid:04d}.json'
    previous=json.loads(job.read_text()) if job.exists() else {}
    if previous:
        if previous.get('status')=='complete' and pid in completed_pairs(root,'cg1_a'):return True
        previous.update(status='budget_review_required',reason='prior construction reservation consumed; no automatic fresh cap')
        write(job,previous);return False
    try:
        run_job(root,f'production_cg1_a_{pid:04d}',command(root,'cg1_a',[pid]),300)
        return True
    except RuntimeError:
        state=json.loads(job.read_text());log=Path(state['log']).read_text(errors='replace')
        if state.get('returncode')==-9 or 'Runtime budget reached; checkpoint retained for explicit resume' in log:
            state['status']='budget_exhausted';write(job,state);return False
        raise


def write_report(root,n):
    rows={}
    for method in METHODS:
        values=[]
        for model in MODELS:
            path=root/'evaluation'/method/model/'rows.json'
            if path.exists():values.extend(json.loads(path.read_text()))
        rows[method]=values
    report=build_panel_report(rows,n)
    folder=root/'provisional'/f'n{n:03d}'
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'comparison.json').write_text(json.dumps(report,indent=2))
    lines=[f'MPC comparison: first {n}/200 fixed pairs ({report["interpretation"]}).',
           '', '| Method | Scores | AvgSim | ASR≥0.5 |','|---|---:|---:|---:|']
    for row in report['methods']:
        mean=f'{row["mean_score"]:.4f}' if row['mean_score'] is not None else '—'
        asr=f'{row["asr_ge_05"]:.2%}' if row['asr_ge_05'] is not None else '—'
        lines.append(f'| {row["method"]} | {row["n_scores"]}/{n*3} | {mean} | {asr} |')
    (folder/'COMPARISON.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return report


def evaluate_panel(root,n):
    from launch import private_env
    private_env()
    panel=root/'provisional'/f'n{n:03d}';panel.mkdir(parents=True,exist_ok=True)
    for method in METHODS:
        if method=='mpc':continue
        if not set(range(n)).issubset(completed_pairs(root,method)):continue
        partial=subset_index(json.loads(index_path(root,method).read_text()),list(range(n)))
        path=panel/f'{method}_attack_index.json';path.write_text(json.dumps(partial,indent=2))
        output=root/'evaluation'/method
        # Keep immutable previous milestone artifacts while canonical caches grow.
        previous=root/'provisional'/f'n{n:03d}'/method
        if output.exists():
            import shutil
            for file in output.rglob('*.json'):
                if file.name in ('rows.json','summary.json','evaluation_protocol.json'):
                    target=previous/'before_growth'/file.relative_to(output)
                    if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,target)
        from attack_pipeline import run_job
        run_job(root,f'evaluation_{method}_n{n:03d}',[sys.executable,'-u',str(root/'code/caption_eval.py'),
             '--molab','--allow-downloads','--attack-index',str(path),'--output-dir',str(output),
             '--reference-cache-root',str(root/'evaluation/mpc'),
             '--protocol',str(root/'code/exp1_osrt_no_ot/vendor/eval_protocol_v32.py'),
             '--expected-pairs',str(n),'--expected-steps','300','--config-ids',partial['runs'][0]['config_id'],
             '--skip-clean-controls','--batch-size','2'])
        # Snapshot the exact completed milestone, preserving the same caption realization.
        import shutil
        for file in output.rglob('*.json'):
            if file.name in ('rows.json','summary.json','evaluation_protocol.json'):
                target=panel/method/file.relative_to(output)
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,target)
    return write_report(root,n)


def run(root,workers=1):
    from attack_pipeline import command,run_job,write
    if workers==2:
        workers=measure_workers(root)
    exhausted=[]
    for path in (root/'jobs').glob('production_cg1_a_*.json'):
        previous=json.loads(path.read_text())
        if previous.get('status')!='complete':
            pid=int(path.stem.rsplit('_',1)[1]);exhausted.append(pid)
            if previous.get('status') not in ('budget_exhausted','budget_review_required'):
                previous.update(status='budget_review_required',reason='unsettled/failed prior attempt consumes reservation')
                write(path,previous)
    for n in pending_milestones(root):
        write(root/'progressive_status.json',dict(stage='attacks',milestone=n,steps=300))
        def method_job(method):
            pending=sorted(set(range(n))-completed_pairs(root,method))
            if pending:run_job(root,f'production_{method}_n{n:03d}',command(root,method,pending))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(method_job,m) for m in ('exp1','exp16','local_ot')]
            for future in futures:future.result()
        for pid in sorted(set(range(n))-completed_pairs(root,'cg1_a')):
            if pid in exhausted:continue
            if not cg1_pair(root,pid):exhausted.append(pid)
        write(root/'progressive_status.json',dict(stage='waiting_mpc_shared_references',milestone=n))
        while not all((root/'evaluation/mpc'/m/'summary.json').exists() for m in MODELS):
            from session_budget import current_timeout
            current_timeout(root,None);time.sleep(10)
        write(root/'progressive_status.json',dict(stage='caption_judge',milestone=n))
        report=evaluate_panel(root,n)
        write(root/'progressive_status.json',dict(stage='milestone_reported',milestone=n,status=report['status'],
                                                 cg1_a_budget_exhausted_pairs=sorted(set(exhausted))))
    write(root/'attacks/complete.json',dict(status='incomplete_budget_exhausted' if exhausted else 'complete',
          methods=4,evaluated_methods=list(METHODS),expected_scores=3000,pairs=200,steps=300,
          cg1_a_budget_exhausted_pairs=sorted(set(exhausted))))


def pending_milestones(root):
    """Never feed a larger existing caption cache into a smaller panel on resume."""
    floor=0
    for method in METHODS:
        if method=='mpc':continue
        path=root/'evaluation'/method/'evaluation_protocol.json'
        if path.exists():
            n=json.loads(path.read_text())['expected_pairs']
            if n not in MILESTONES:raise ValueError('Existing evaluation uses an unlocked panel size')
            floor=max(floor,n)
    status=root/'progressive_status.json'
    finished=0
    if status.exists():
        record=json.loads(status.read_text())
        if record.get('stage')=='milestone_reported':finished=record['milestone']
    return [n for n in MILESTONES if n>=floor and n>finished]


def measure_workers(root):
    """Use four credited 300-step endpoints; never regenerate a completed attack.

    Fixed-shape Exp1+Exp16 pair0 are sequential, pair1 are concurrent. Pair
    content differs, so this is an operational throughput estimate, not a
    randomized benchmark or a scientific attack-effectiveness comparison.
    """
    from attack_pipeline import command,run_job,write
    path=root/'throughput_decision.json'
    if path.exists():
        decision=json.loads(path.read_text())
        return decision['selected_workers']
    if any(completed_pairs(root,m)&{0,1} for m in ('exp1','exp16')):
        write(path,dict(selected_workers=1,reason='completed pilot endpoints exist; refusing duplicate timing runs'))
        return 1
    sequential=[]
    for method in ('exp1','exp16'):
        sequential.append(run_job(root,'timing_sequential_'+method,command(root,method,[0])))
    began=time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(run_job,root,'timing_parallel_'+method,command(root,method,[1]))
                     for method in ('exp1','exp16')]
            parallel=[f.result() for f in futures]
    except RuntimeError:
        logs='\n'.join((root/'logs'/('timing_parallel_'+m+'.log')).read_text(errors='replace')
                       for m in ('exp1','exp16'))
        if 'out of memory' not in logs.lower():raise
        write(path,dict(selected_workers=1,reason='two-worker GPU allocation exceeded memory; completed endpoints retained'))
        return 1
    parallel_wall=time.monotonic()-began
    sequential_wall=sum(r['elapsed_seconds'] for r in sequential)
    ratio=sequential_wall/parallel_wall
    chosen=2 if ratio>=1.10 else 1
    write(path,dict(selected_workers=chosen,sequential_two_endpoints_seconds=sequential_wall,
          parallel_two_endpoints_seconds=parallel_wall,throughput_ratio=ratio,threshold=1.10,
          tasks=['Exp1/pair0 + Exp16/pair0 sequential','Exp1/pair1 + Exp16/pair1 parallel'],
          steps_per_endpoint=300,completed_endpoints_credited_to_production=True,
          limitation='different pair content; operational estimate on fixed-shape CLIP workload',
          cg1_a_scheduling='isolated regardless of throughput result'))
    return chosen
